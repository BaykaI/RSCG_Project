"""Explanations of the displayed quantities and interactive table tooltips."""

import tkinter as tk


ANGLE_SIGN = '\nПоложительный угол отсчитывается против часовой стрелки, отрицательный — по часовой. Единица: градус.'

VARIABLE_HELP = {
    r'$q_0$': (
        'q₀ — начальный ракурс ОС',
        'Угол между начальным направлением скорости ОС и направлением от ОС к ОУ. '
        'Показывает исходную взаимную геометрию движения объектов. В таблице приведён модуль угла от 0° до 180°.'),
    r'$l_0$, м': (
        'l₀ — начальная дальность',
        'Расстояние между ОС и ОУ в момент t = 0. Задаёт начальную длину линии визирования. Единица: метр.'),
    r'$V_{\mathrm{ОС}}$, м/с': (
        'V_ОС — заданная скорость объекта слежения',
        'Скорость ОС относительно воздушной среды, заданная в исходных условиях. '
        'Вектор на графике показывает путевую скорость: к воздушной скорости добавляется ветер. Единица: м/с.'),
    r'$V_{\mathrm{ОУ}}$, м/с': (
        'V_ОУ — заданная скорость объекта управления',
        'Скорость ОУ относительно воздушной среды. Определяет продвижение ОУ за шаг и связь ускорения с поворотом. '
        'Вектор на графике показывает путевую скорость с учётом ветра. Единица: м/с.'),
    r'$a_{\max}$, м/с²': (
        'a_max — предельное нормальное ускорение ОУ',
        'Ограничивает быстроту поворота ОУ: предельная угловая скорость равна a_max / V_ОУ. '
        'При нехватке ускорения ОУ не может сразу принять требуемое направление. Единица: м/с².'),
    r'$\Delta t$, с': (
        'Δt — шаг моделирования',
        'Промежуток модельного времени между соседними расчётными состояниями. '
        'Одно нажатие «Вперёд» добавляет один такой шаг. Влияет на детализацию траектории и численных оценок. Единица: секунда.'),
    r'$t$, с': (
        't — текущее модельное время',
        'Время от начала расчёта до выбранного шага. При просмотре назад показывает время отображённого состояния. Единица: секунда.'),
    r'$R$, м': (
        'R — текущая дальность',
        'Расстояние между ОС и ОУ на выбранном шаге, то есть длина текущей линии визирования. '
        'При R не больше порога контакта расчёт фиксирует условный контакт. Единица: метр.'),
    r'$a_n$, м/с²': (
        'a_n — реализованное нормальное ускорение ОУ',
        'Ускорение, соответствующее фактическому изменению направления воздушной скорости ОУ за шаг: '
        'a_n = V_ОУ · Δϑ / Δt, где Δϑ задан в радианах. '
        'Знак показывает сторону поворота: плюс — против часовой стрелки. Единица: м/с².'),
    r'$\varphi_0$': (
        'φ₀ — заданный угол упреждения',
        'Постоянный угол, который метод стремится выдерживать между линией визирования от ОУ к ОС '
        'и воздушной скоростью ОУ. Позволяет направлять ОУ с упреждением относительно текущего положения ОС.' + ANGLE_SIGN),
    r'$\varphi$': (
        'φ — текущий угол упреждения',
        'Измеряется в точке ОУ от линии визирования к ОС до направления воздушной скорости ОУ. '
        'В методе постоянного упреждения сравнивается с заданным φ₀; разность φ − φ₀ характеризует отклонение от требуемого направления.' + ANGLE_SIGN),
    r'$N$': (
        'N — коэффициент пропорционального наведения',
        'Задаёт усиление реакции на вращение линии визирования: требуемое нормальное ускорение '
        'a_n = N · V_сбл · ω_ЛВ при положительной скорости сближения. '
        'Чем больше N, тем сильнее команда поворота при прочих равных; фактический поворот ограничен a_max. Коэффициент безразмерный.'),
    r'$N_P;\ N_D$': (
        'N_P и N_D — коэффициенты пропорционально-дифференциального наведения',
        'N_P определяет реакцию на угловую скорость линии визирования, N_D — на изменение этой скорости. '
        'В модели команда: a_n = V_сбл · (N_P · ω_ЛВ + N_D · dω_ЛВ/dt) при положительной скорости сближения. '
        'N_P безразмерный, N_D имеет размерность времени (с).'),
    r'$\varepsilon$': (
        'ε — угол линии визирования',
        'Измеряется в точке ОУ от положительного направления локальной оси Xg до направления на ОС. '
        'Показывает, где находится ОС относительно горизонтали; изменение ε во времени означает вращение линии визирования.' + ANGLE_SIGN),
    r'$q_{\mathrm{ОУ}}$': (
        'q_ОУ — угол скорости ОУ относительно линии визирования',
        'Измеряется в точке ОУ от направления на ОС до путевой скорости ОУ с учётом ветра. '
        'Показывает, насколько направление движения ОУ отклонено от направления на ОС. '
        'При q_ОУ = 0° скорость направлена вдоль линии визирования к ОС.' + ANGLE_SIGN),
    r'$q_{\mathrm{ОС}}$': (
        'q_ОС — угол скорости ОС относительно направления на ОУ',
        'Измеряется в точке ОС от направления к ОУ до путевой скорости ОС с учётом ветра. '
        'Описывает текущий ракурс ОС. Начальный луч направлен от ОС к ОУ — обратно линии визирования, заданной от ОУ.' + ANGLE_SIGN),
    r'$|h|$, м': (
        '|h| — модуль мгновенной оценки промаха',
        'В модели вычисляется как |R² · ω_ЛВ / V_ОУ|, где ω_ЛВ — угловая скорость линии визирования, '
        'а V_ОУ — заданная воздушная скорость. Характеризует текущую геометрию относительного движения; '
        'последующие манёвры могут изменить итог сближения. Единица: метр.'),
    r'$R_{\min}$, м': (
        'R_min — минимальная расчётная дальность',
        'Наименьшее расстояние между ОС и ОУ среди всех рассчитанных дискретных состояний. '
        'Появляется после окончания расчёта. Минимум между шагами может отличаться от этого значения. Единица: метр.'),
    r'$h_{\mathrm{дин}}$, м': (
        'h_дин — оценка динамической ошибки',
        'Оценка ошибки из-за манёвра ОС: h_дин ≈ R · J_ОС / (V_сбл · (N₀ − 2)), '
        'где J_ОС — заданное нормальное ускорение ОС. Рассчитывается при N₀ > 2, положительных V_сбл и J_ОС. Единица: метр.'),
    r'$\sigma_h$, м': (
        'σ_h — оценка СКО флюктуационной ошибки',
        'Описывает разброс промаха из-за шумов угловых измерений в принятой упрощённой модели: '
        'σ_h = √(N₀ · G_уш1(0) / (4 · T_ук)). '
        'Использует настройки анализа точности и вычисляется при положительных параметрах. Единица: метр.'),
}


def variable_help(label, method):
    title, description = VARIABLE_HELP[label]
    if label == r'$q_{\mathrm{ОУ}}$' and method == 'Прямой метод':
        description += '\nВ прямом методе без ветра и при достаточной манёвренности этот угол стремится к нулю.'
    return f'{title}\n\n{description}'


class TableHelp:
    """Hover for a short delay, or click to keep an explanation open."""

    def __init__(self, window):
        self.window = window
        self.canvas = window.canvas
        self.popup = None
        self.pending = None
        self.cells = ()
        self.pinned = False
        self.hover_text = ''
        self.canvas.mpl_connect('motion_notify_event', self.on_motion)
        self.canvas.mpl_connect('button_press_event', self.on_click)
        self.canvas.mpl_connect('figure_leave_event', self.on_leave)
        self.canvas.mpl_connect('resize_event', lambda event: self.hide())
        self.canvas.get_tk_widget().bind('<Escape>', lambda event: self.hide(), add='+')

    def hit(self, event):
        if event.inaxes != self.window.table_ax or event.x is None or event.y is None:
            return ()
        renderer = self.canvas.get_renderer()
        for table in self.window.table_ax.tables:
            for (row, col), cell in table.get_celld().items():
                if cell.get_window_extent(renderer).contains(event.x, event.y):
                    return tuple(table[row, column] for column in (0, 1))
        return ()

    def hide(self, redraw=True):
        if self.pending is not None:
            self.window.after_cancel(self.pending)
            self.pending = None
        if self.popup is not None:
            self.popup.destroy()
            self.popup = None
        for cell in self.cells:
            cell.set_facecolor('white')
        changed = bool(self.cells)
        self.cells = ()
        self.pinned = False
        self.hover_text = ''
        self.canvas.get_tk_widget().configure(cursor='')
        if changed and redraw:
            self.canvas.draw_idle()

    def select(self, cells):
        self.cells = cells
        self.hover_text = cells[0]._help_text
        for cell in cells:
            cell.set_facecolor('#edf4ff')
        self.canvas.get_tk_widget().configure(cursor='hand2')
        self.canvas.draw_idle()

    def position(self, event):
        gui = getattr(event, 'guiEvent', None)
        if gui is not None and hasattr(gui, 'x_root'):
            return gui.x_root + 12, gui.y_root + 16
        widget = self.canvas.get_tk_widget()
        return int(widget.winfo_rootx() + event.x + 12), int(widget.winfo_rooty() + self.window.fig.bbox.height - event.y + 16)

    def show(self, position):
        self.pending = None
        if not self.cells:
            return
        if self.popup is not None:
            self.popup.destroy()
        top = self.popup = tk.Toplevel(self.window.winfo_toplevel())
        top.wm_overrideredirect(True)
        top.attributes('-topmost', True)
        label = tk.Label(top, text=self.hover_text + '\n\nEsc или щелчок вне строки — закрыть.',
                         justify='left', wraplength=460, bg='#fff8c8', fg='#222',
                         padx=12, pady=10, relief='solid', borderwidth=1,
                         font=(self.window.font_family, 10 + self.window._font_delta))
        label.pack()
        top.update_idletasks()
        x = max(0, min(position[0], top.winfo_screenwidth() - top.winfo_reqwidth() - 6))
        y = max(0, min(position[1], top.winfo_screenheight() - top.winfo_reqheight() - 6))
        top.geometry(f'+{x}+{y}')
        top.bind('<Button-1>', lambda event: self.hide())
        top.bind('<Escape>', lambda event: self.hide())

    def on_motion(self, event):
        if self.pinned:
            return
        cells = self.hit(event)
        if cells == self.cells:
            return
        self.hide()
        if cells:
            self.select(cells)
            position = self.position(event)
            self.pending = self.window.after(400, lambda: self.show(position))

    def on_click(self, event):
        if event.button != 1:
            return
        cells = self.hit(event)
        close = cells == self.cells and self.pinned
        self.hide()
        if cells and not close:
            self.select(cells)
            self.pinned = True
            self.canvas.get_tk_widget().focus_set()
            self.show(self.position(event))

    def on_leave(self, event):
        if not self.pinned:
            self.hide()
