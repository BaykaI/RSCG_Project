from __future__ import annotations

import base64
import io
import time
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.text import Text
from matplotlib.ticker import NullFormatter
from .fonts import configure_fonts, FontScale, configure_plot_ticks, GostLogFormatter
from .trajectory_plot import draw_trajectory, scale_drawing
from .table_help import TableHelp
from .time_step_help import TIME_STEP_INFO

from core.math2d import vec, norm, from_deg
from core.simulator import (
    PROPORTIONAL_METHOD,
    DIRECT_LEAD_METHOD,
    PURSUIT_METHOD,
    PD_METHOD,
    simulate_direct_discrete,
    simulate_direct_lead_discrete,
    simulate_pursuit_discrete,
    simulate_parallel_discrete,
    simulate_proportional_discrete,
    simulate_pd_discrete,
    make_step_arrays,
)

COLOR_MAP = {
    "серый": "0.45",
    "синий": "#1f77b4",
    "зеленый": "#2ca02c",
    "фиолетовый": "#9467bd",
    "коричневый": "#8c564b",
    "черный": "black",
}
STYLE_MAP = {
    "сплошная": "-",
    "штриховая": "--",
    "штрихпунктирная": "-.",
    "пунктирная": ":",
}
MAX_STEP_LABELS = 60

METHOD_INFO = {
    "Прямой метод": {
        "section": "4.1",
        "title": "Метод прямого наведения",
        "definition": (
            "Продольная ось ОУ O_PX_1 = OX_СВ связанной СК в каждый момент "
            "времени должна совмещаться с направлением на цель; требуемый "
            "угол q_T должен быть равен нулю."
        ),
        "formulas": [
            (r"$\varphi_{\mathrm{Ц}} = \vartheta - \varepsilon$",
             "(4) Взаимная связь углов"),
            (r"$\varphi_{\mathrm{Ц}} = 0,\quad \vartheta = \varepsilon$",
             "(5)–(6) Уравнение идеальной связи"),
            (r"$\Delta = \varphi_{\mathrm{Ц}} = \vartheta - \varepsilon$",
             "(7)–(8) Параметр рассогласования (алгоритм траекторного управления)"),
        ],
        "advantages": [
            "инвариантность к дальности наведения и высоте полёта цели и ОУ",
            "относительная простота КБА: измеряются непосредственно бортовые "
            "пеленги φ_г и φ_в (БРЛС, РЛС, ТГС) или углы ϑ и ε с их "
            "последующим вычитанием",
            "возможность применения неподвижного координатора при совпадении "
            "осей ОУ и координатора",
        ],
        "disadvantages": [
            "ограниченность применения — только по неподвижным целям "
            "(V_цели << V_ОУ)",
            "низкая точность наведения — большие поперечные (нормальные) "
            "перегрузки ОУ на конечном этапе наведения (даже по неподвижным "
            "целям)",
            "влияние ветра — искривление траектории за счёт сноса (кривизна "
            "тем больше, чем меньше скорость ОУ и больше скорость ветра в "
            "поперечном направлении)",
        ],
    },
    DIRECT_LEAD_METHOD: {
        "section": "4.2",
        "title": "Метод прямого наведения с постоянным углом упреждения",
        "definition": (
            "В течение всего времени полёта ОУ угол между продольной осью и "
            "линией визирования остаётся постоянным (развитие метода прямого "
            "наведения)."
        ),
        "formulas": [
            (r"$\varphi_{\mathrm{Ц}} = \varphi_0,\quad "
             r"\vartheta - \varepsilon = \varphi_0$",
             "(9)–(10) Уравнение идеальной связи"),
            (r"$\Delta = \varphi_{\mathrm{Ц}} - \varphi_0 = "
             r"\vartheta - \varepsilon - \varphi_0$",
             "(11)–(12) Параметр рассогласования"),
        ],
        "notes": (
            "Метод обеспечивает меньшую кривизну траектории. Реализация — "
            "аналогична прямому методу."
        ),
    },
    PURSUIT_METHOD: {
        "section": "4.3",
        "title": "Метод погони (флюгерный метод)",
        "definition": (
            "Метод погони — с ЛВ «ОУ–цель» непрерывно совмещается вектор "
            "скорости ОУ. Флюгерный метод — с ЛВ непрерывно совмещается "
            "вектор воздушной скорости ОУ. При движении ОУ в невозмущённой "
            "атмосфере оба метода идентичны."
        ),
        "formulas": [
            (r"$q = 0,\quad \theta = \varepsilon,\quad "
             r"\varphi_{\mathrm{Ц}} = \alpha$",
             "(13)–(15) Уравнение идеальной связи"),
            (r"$\Delta = q = \theta - \varepsilon = "
             r"\varphi_{\mathrm{Ц}} - \alpha$",
             "(16)–(18) Параметр рассогласования"),
        ],
        "notes": (
            "Особенности: ОУ независимо от своего начального положения "
            "стремится выйти строго «в хвост» цели; при α = 0 (β = 0) метод "
            "вырождается в метод прямого наведения."
        ),
        "advantages": [
            "инвариантность к дальности наведения и высоте полёта цели и ОУ",
            "компенсирует наличие угла атаки и скольжения",
        ],
        "disadvantages": [
            "ограниченность применения — только по неподвижным целям и при "
            "отсутствии ветра",
            "искривление траектории за счёт движения цели или бокового ветра",
            "несовпадение мгновенного направления взаимного перемещения с "
            "направлением на цель — необходимость угла упреждения "
            "(треугольник скоростей)",
            "кривизна траектории тем больше, чем больше скорость ОУ и "
            "скорость цели (ветра) в поперечном направлении",
            "увеличение ошибок и времени наведения, уменьшение дальности "
            "действия, сложность маневра в диапазоне допустимых перегрузок "
            "на среднем и конечном этапах наведения",
            "усложнение КБА по сравнению с реализацией прямого метода: "
            "измерение φ_Ц и угла атаки/скольжения (углометр БРЛС, РЛС, "
            "ТГС; ФД — флюгерный датчик)",
        ],
    },
    "Параллельное сближение": {
        "section": "4.4",
        "title": "Метод параллельного сближения (в мгновенную точку встречи)",
        "definition": (
            "В любой момент времени вектор скорости ОУ направлен в "
            "упреждённую точку (линия визирования перемещается параллельно "
            "сама себе)."
        ),
        "formulas": [
            (r"$\omega = \dot{\varepsilon} = "
             r"\dfrac{V_P \sin q_P - V_{\mathrm{Ц}} \sin q_{\mathrm{Ц}}}{R} "
             r"\approx 0$",
             "(19) Условие выполнения"),
            (r"$\dot{\varepsilon} = 0,\quad \varepsilon = \varepsilon_{R_0}$",
             "(20)–(21) Уравнение метода (вариант)"),
            (r"$q_{P\mathrm{T}} \approx "
             r"\dfrac{V_{\mathrm{Ц}}}{V_P}\,\sin q_{\mathrm{Ц}}$",
             "(22) Уравнение метода (вариант)"),
            (r"$\Delta = \dot{\varepsilon}$",
             "(23) Параметр рассогласования (вариант)"),
            (r"$\Delta = \varepsilon - \varepsilon_{D_0}$",
             "(24) Параметр рассогласования (вариант)"),
            (r"$V_{\mathrm{Ц}} \sin q_{\mathrm{Ц}} = V_P \sin q_P$",
             "(25)"),
            (r"$\Delta = q_P - "
             r"\dfrac{V_{\mathrm{Ц}}}{V_P}\,\sin q_{\mathrm{Ц}}$",
             "(26) Параметр рассогласования (вариант)"),
        ],
        "notes": (
            "При наведении на неманеврирующую цель траектория ОУ "
            "прямолинейна. Для реализации метода необходим состав "
            "измерителей (датчиков), аналогичный реализации метода погони."
        ),
    },
    PROPORTIONAL_METHOD: {
        "section": "4.5",
        "title": "Метод пропорционального наведения",
        "definition": (
            "Вариант 1: в любой момент времени угловая скорость вращения "
            "вектора скорости ОУ в плоскости управления должна быть "
            "пропорциональна угловой скорости линии визирования ОУ–Ц.\n"
            "Вариант 2: в любой момент времени нормальное (боковое) "
            "ускорение ОУ в плоскости управления должно быть пропорционально "
            "угловой скорости линии визирования ОУ–Ц и скорости ОУ."
        ),
        "formulas": [
            (r"$J^{\mathrm{Треб}}_{\mathrm{УР}} = "
             r"N_0\,|\dot{r}|\,\omega + 1{,}5\,J_{\mathrm{Ц}}$",
             "(27) Оптимальное уравнение (согласно ТОУ)"),
            (r"$^{*}J^{\mathrm{Треб}}_{\mathrm{УР}} = "
             r"N_0\,|\dot{r}|\,\omega$",
             "(28) Упрощённое уравнение (цель равномерно прямолинейно)"),
            (r"$\Delta = N_0\,|\dot{r}|\,\omega + 1{,}5\,J_{\mathrm{Ц}} "
             r"- J_{\mathrm{УР}}$",
             "(29) Параметр рассогласования (оптимальный)"),
            (r"$^{*}\Delta = N_0\,|\dot{r}|\,\omega - J_{\mathrm{УР}}$",
             "(30) Параметр рассогласования (упрощённый)"),
            (r"$\dot{\theta} = "
             r"\dfrac{N_0\,|\dot{r}|}{V_{\mathrm{УР}}}\,\omega = C\,\omega$",
             "(31) Формулировка через угловую скорость (вариант 1)"),
            (r"$\Delta = \dot{\theta} - C\,\omega$",
             "(33) Параметр рассогласования (вариант 1)"),
            (r"$J^{\mathrm{Треб}}_{\mathrm{УР}} = "
             r"C\,V_{\mathrm{УР}}\,\omega = N_0\,|\dot{r}|\,\omega$",
             "(35) Формулировка через нормальное ускорение (вариант 2)"),
            (r"$\Delta = C\,V_{\mathrm{УР}}\,\omega - J_{\mathrm{УР}}$",
             "(36) Параметр рассогласования (вариант 2)"),
        ],
        "notes": (
            "N_0 = 3 — навигационная постоянная; ṙ — скорость сближения; "
            "J_Ц — нормальное (боковое) ускорение цели. При пропорциональном "
            "наведении управление безынерционного объекта формируется "
            "пропорционально ускорению цели J_Ц."
        ),
    },
    PD_METHOD: {
        "section": "4.5",
        "title": "Пропорционально-дифференциальный метод (расширение 4.5)",
        "definition": (
            "Расширение пропорционального наведения дифференциальной "
            "составляющей: к слагаемому N_0·|ṙ|·ω добавляется численная "
            "оценка λ̈ — производной угловой скорости ЛВ, упреждающая "
            "ускорение цели (по смыслу аналогично слагаемому 1,5·J_Ц "
            "в оптимальном уравнении 4.5)."
        ),
        "formulas": [
            (r"$J^{\mathrm{Треб}}_{\mathrm{УР}} = "
             r"N_0\,|\dot{r}|\,\omega + 1{,}5\,J_{\mathrm{Ц}}$",
             "(27) Оптимальное уравнение пропорционального наведения"),
            (r"$^{*}J^{\mathrm{Треб}}_{\mathrm{УР}} = "
             r"N_0\,|\dot{r}|\,\omega$",
             "(28) Упрощённое уравнение пропорционального наведения"),
        ],
        "notes": (
            "Дифференциальная часть упреждает ускорение цели и уменьшает "
            "промах при манёврах (раздел 4.5 семинара рассматривает "
            "оптимальный и упрощённый варианты)."
        ),
    },
}

class MainWindow(tk.Frame):
    def __init__(self, master):
        self.font_family = configure_fonts(master)
        super().__init__(master)
        self.vars = {}
        self.result = None
        self._session = None
        self._run_parameters = {}
        self.sampled_missile = None
        self.sampled_target = None
        self.sampled_times = None
        self.sampled_state_idx = None
        self.efficiency = None
        self.current_step = 0
        self._finishing = False
        self._finish_after = None
        self._font_delta = 0
        self._plot_zoom = 1.0
        self._pan_start = None
        self.history = []
        self._saved_history_entry = None
        self._sections = {}
        self._sidebar_visible = True
        self._formula_cache: dict = {}
        self._build_ui()
        self._font_scale = FontScale(master, self.font_family)
        master.bind("<Control-equal>", lambda event: self._change_font_size(1))
        master.bind("<Control-plus>", lambda event: self._change_font_size(1))
        master.bind("<Control-minus>", lambda event: self._change_font_size(-1))
        master.bind("<Control-0>", lambda event: self._change_font_size(reset=True))
        draw_trajectory(self)
        self._update_nav_buttons()
        self.canvas.draw_idle()

    def _build_ui(self):
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        sidebar = self.sidebar = ttk.Frame(self)
        sidebar.grid(row=0, column=0, sticky="nsw")
        sidebar.rowconfigure(0, weight=1)
        sidebar.columnconfigure(0, weight=1)
        sidebar_canvas = tk.Canvas(sidebar, highlightthickness=0, width=400)
        sidebar_canvas.grid(row=0, column=0, sticky="nsew")
        sidebar_scrollbar = ttk.Scrollbar(sidebar, orient="vertical", command=sidebar_canvas.yview)
        sidebar_scrollbar.grid(row=0, column=1, sticky="ns")
        sidebar_canvas.configure(yscrollcommand=sidebar_scrollbar.set)

        left = ttk.Frame(sidebar_canvas, padding=10)
        sidebar_window = sidebar_canvas.create_window((0, 0), window=left, anchor="nw")

        def update_sidebar(_event=None):
            sidebar_canvas.configure(
                scrollregion=sidebar_canvas.bbox("all"), width=left.winfo_reqwidth()
            )

        left.bind("<Configure>", update_sidebar)
        sidebar_canvas.bind(
            "<Configure>",
            lambda event: sidebar_canvas.itemconfigure(sidebar_window, width=event.width),
        )
        left.columnconfigure(1, weight=1)

        right = ttk.Frame(self, padding=10)
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(1, weight=1)
        right.columnconfigure(0, weight=1)
        self.plot_toolbar = ttk.Frame(right)
        self.plot_toolbar.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        self.plot_toolbar.columnconfigure(1, weight=1)
        self.sidebar_toggle = ttk.Button(self.plot_toolbar, text="Скрыть настройки", command=self.toggle_sidebar)
        self.sidebar_toggle.grid(row=0, column=0, sticky="w", pady=(0, 5))
        self.autoscale_var = tk.BooleanVar(value=False)
        self.autoscale_check = ttk.Checkbutton(self.plot_toolbar, text="Автомасштаб", variable=self.autoscale_var,
                                              command=self._redraw_if_ready)
        self.autoscale_check.grid(row=0, column=1, sticky="w", padx=12, pady=(0, 5))
        self._bind_help(self.autoscale_check, "При каждом шаге показывать последние три точки ОУ и текущую точку ОС крупным планом.")

        row = 0

        def entry(key, label, value, help_text="", parent=None):
            nonlocal row
            target = parent if parent is not None else left
            if parent is None:
                r = row
                row += 1
            else:
                r = target.grid_size()[1]
            lbl = ttk.Label(target, text=label)
            lbl.grid(row=r, column=0, sticky="w", pady=2)
            self.vars[key] = tk.StringVar(value=value)
            ent = ttk.Entry(target, textvariable=self.vars[key], width=18)
            ent.grid(row=r, column=1, sticky="ew", pady=2)
            if help_text:
                self._bind_help(lbl, help_text)
                self._bind_help(ent, help_text)

        ttk.Label(left, text="Методы наведения", font=(self.font_family, 11, "bold")).grid(row=row, column=0, columnspan=2, sticky="w")
        row += 1

        ttk.Label(left, text="Подсказка: ПКМ по любому элементу — описание", foreground="#666", font=(self.font_family, 8, "italic")).grid(row=row, column=0, columnspan=2, sticky="w", pady=(0, 4))
        row += 1

        method_label = ttk.Label(left, text="Метод")
        method_label.grid(row=row, column=0, sticky="w", pady=2)
        self.method_var = tk.StringVar(value="Прямой метод")
        self.method_combo = ttk.Combobox(
            left,
            textvariable=self.method_var,
            values=[
                "Прямой метод",
                DIRECT_LEAD_METHOD,
                PURSUIT_METHOD,
                "Параллельное сближение",
                PROPORTIONAL_METHOD,
                PD_METHOD,
            ],
            state="readonly",
        )
        self.method_combo.grid(row=row, column=1, sticky="ew", pady=2)
        self.method_combo.bind("<<ComboboxSelected>>", lambda event: self._sync_method_controls())
        method_combo_help = (
            "Выбор закона наведения. Влияет на формулу расчёта требуемого курса "
            "ракеты на каждом шаге. Краткое описание текущего метода — в рамке "
            "ниже."
        )
        self._bind_help(method_label, method_combo_help)
        self._bind_help(self.method_combo, method_combo_help)
        row += 1

        desc_container, desc_body, desc_header = self._make_collapsible(left, "Описание метода")
        desc_container.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(2, 6))
        self._bind_help(desc_header, "Описание выбранного метода с формулами (по материалам семинара 3). ЛКМ по заголовку — свернуть/развернуть.")

        self.method_description_text = self._create_description_text(desc_body)
        self._bind_help(self.method_description_text, "Описание выбранного метода: определение, формулы, достоинства и недостатки (по семинару 3).")
        row += 1

        ttk.Separator(left, orient="horizontal").grid(row=row, column=0, columnspan=2, sticky="ew", pady=6)
        row += 1

        mu_container, mu_body, mu_header = self._make_collapsible(left, "ОУ — объект управления (ракета)", expanded=True)
        mu_container.grid(row=row, column=0, columnspan=2, sticky="ew")
        self._bind_help(mu_header, "Блок начальных параметров ракеты (объекта управления). ЛКМ по заголовку — свернуть/развернуть.")
        row += 1
        entry("mx", "x ОУ, м", "1000",
              "Начальная координата X ракеты (объекта управления) в метрах. Задаёт стартовую точку дискретной траектории ОУ.",
              parent=mu_body)
        entry("mz", "y ОУ, м", "0",
              "Начальная координата Y объекта управления в метрах.",
              parent=mu_body)
        entry("mspeed", "V ОУ, м/с", "450",
              "Модуль воздушной скорости ракеты V_р, м/с. Из него формируется вектор курса: V_возд = V_р · e_курс. Путевая скорость: V_пут = V_возд + W.",
              parent=mu_body)
        entry("mcourse", "курс ОУ, град", "45",
              "Начальный курс ракеты — угол вектора V_возд от оси OX, град. Используется на первом шаге; далее курс пересчитывается законом наведения.",
              parent=mu_body)
        entry("man", "a_n max, м/с²", "80",
              "Максимальная нормальная перегрузка ракеты a_n_max, м/с². Ограничивает скорость разворота: |Δϑ| / dt ≤ a_n_max / V_р. Если требуемый поворот превышает лимит — обрезается.",
              parent=mu_body)

        ttk.Separator(left, orient="horizontal").grid(row=row, column=0, columnspan=2, sticky="ew", pady=6)
        row += 1

        os_container, os_body, os_header = self._make_collapsible(left, "ОС — объект сопровождения (цель)", expanded=True)
        os_container.grid(row=row, column=0, columnspan=2, sticky="ew")
        self._bind_help(os_header, "Блок начальных параметров цели (объекта сопровождения). ЛКМ по заголовку — свернуть/развернуть.")
        row += 1
        entry("tx", "x ОС, м", "2000",
              "Начальная координата X цели (объекта сопровождения), м.",
              parent=os_body)
        entry("tz", "y ОС, м", "3000",
              "Начальная координата Y объекта сопровождения, м.",
              parent=os_body)
        entry("tspeed", "V ОС, м/с", "120",
              "Модуль воздушной скорости цели V_ц, м/с.",
              parent=os_body)
        entry("tcourse", "курс ОС, град", "25",
              "Курс цели (угол вектора скорости от оси OX), град. Цель движется равномерно прямолинейно (в текущей модели — без манёвров).",
              parent=os_body)

        ttk.Separator(left, orient="horizontal").grid(row=row, column=0, columnspan=2, sticky="ew", pady=6)
        row += 1

        params_container, params_body, params_header = self._make_collapsible(left, "Параметры расчета")
        params_container.grid(row=row, column=0, columnspan=2, sticky="ew")
        self._bind_help(params_header, "Численные параметры моделирования (ветер, dt, t_max, R_контакта) и коэффициенты выбранного метода. ЛКМ по заголовку — свернуть/развернуть.")
        row += 1

        time_container, time_body, time_header = self._make_collapsible(left, "Выбор шага времени Δt")
        time_container.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(2, 6))
        self._bind_help(time_header, "Как выбрать шаг времени: относительная скорость, ускорение, формулы и проверка точности. ЛКМ — свернуть/развернуть.")
        self.time_step_description_text = self._create_description_text(time_body)
        self._populate_info(self.time_step_description_text, TIME_STEP_INFO)
        row += 1

        entry("windx", "ветер x, м/с", "0",
              "Компонента вектора ветра W по X, м/с. Прибавляется к воздушной скорости: V_пут = V_возд + W. Именно ветер делает поведение метода погони отличным от прямого метода.",
              parent=params_body)
        entry("windz", "ветер y, м/с", "0",
              "Компонента вектора ветра W по Y, м/с.",
              parent=params_body)
        entry("dt", "dt моделирования, с", "1",
              "Шаг дискретного моделирования, с. Уменьшение dt повышает плотность точек и обычно точность расчёта, но увеличивает время счёта. Формулы и рекомендации — в разделе «Выбор шага времени Δt» под параметрами расчёта.",
              parent=params_body)
        entry("tmax", "t_max, с", "120",
              "Максимальное модельное время симуляции, с. Симуляция останавливается по достижении t_max, условного контакта или начала расхождения.",
              parent=params_body)
        entry("hit", "радиус условного контакта, м", "25",
              "Радиус условного контакта R_к, м. При d ≤ R_к фиксируется попадание (hit=True).",
              parent=params_body)

        nr = params_body.grid_size()[1]
        self.navconst_label = ttk.Label(params_body, text="N наведения")
        self.navconst_label.grid(row=nr, column=0, sticky="w", pady=2)
        self.navconst_frame = ttk.Frame(params_body)
        self.navconst_frame.grid(row=nr, column=1, sticky="ew", pady=2)
        self.navconst_frame.columnconfigure(0, weight=1)
        self.navconst_var = tk.DoubleVar(value=3.0)
        self.navconst_label_var = tk.StringVar(value="3.00")

        def update_navconst_label(value):
            self.navconst_label_var.set(f"{float(value):.2f}")

        navconst_scale = ttk.Scale(
            self.navconst_frame,
            from_=3.0,
            to=20.0,
            variable=self.navconst_var,
            command=update_navconst_label,
        )
        navconst_scale.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        ttk.Label(self.navconst_frame, textvariable=self.navconst_label_var, width=5).grid(row=0, column=1, sticky="e")
        navconst_help = (
            "Навигационная константа N (для пропорционального и ПД методов).\n"
            "Формула пропорционального метода:\n"
            "    a_n_cmd = N · V_сбл · λ̇.\n"
            "Чем больше N, тем агрессивнее реакция на скорость вращения ЛВ. "
            "Типичный диапазон 3…5; при N → ∞ метод сходится к параллельному "
            "сближению. В ПД методе это коэффициент Nп."
        )
        self._bind_help(self.navconst_label, navconst_help)
        self._bind_help(navconst_scale, navconst_help)

        lr = params_body.grid_size()[1]
        self.lead_angle_label = ttk.Label(params_body, text="ψ упреждения, град")
        self.lead_angle_label.grid(row=lr, column=0, sticky="w", pady=2)
        self.lead_angle_var = tk.StringVar(value="10")
        self.lead_angle_entry = ttk.Entry(params_body, textvariable=self.lead_angle_var, width=18)
        self.lead_angle_entry.grid(row=lr, column=1, sticky="ew", pady=2)
        lead_help = (
            "Постоянный угол упреждения ψ, град. Применяется только в методе "
            "«Прямой с постоянным углом упреждения». Курс задаётся как "
            "ϑ = ε + ψ, где ε — угол ЛВ. При ψ = 0 совпадает с прямым методом."
        )
        self._bind_help(self.lead_angle_label, lead_help)
        self._bind_help(self.lead_angle_entry, lead_help)

        dr = params_body.grid_size()[1]
        self.navconst_d_label = ttk.Label(params_body, text="Nд (дифф.)")
        self.navconst_d_label.grid(row=dr, column=0, sticky="w", pady=2)
        self.navconst_d_frame = ttk.Frame(params_body)
        self.navconst_d_frame.grid(row=dr, column=1, sticky="ew", pady=2)
        self.navconst_d_frame.columnconfigure(0, weight=1)
        self.navconst_d_var = tk.DoubleVar(value=0.5)
        self.navconst_d_label_var = tk.StringVar(value="0.50")

        def update_navconst_d_label(value):
            self.navconst_d_label_var.set(f"{float(value):.2f}")

        navconst_d_scale = ttk.Scale(
            self.navconst_d_frame,
            from_=0.0,
            to=5.0,
            variable=self.navconst_d_var,
            command=update_navconst_d_label,
        )
        navconst_d_scale.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        ttk.Label(self.navconst_d_frame, textvariable=self.navconst_d_label_var, width=5).grid(row=0, column=1, sticky="e")
        navconst_d_help = (
            "Дифференциальный коэффициент Nд для пропорционально-"
            "дифференциального метода.\n"
            "Формула: a_n_cmd = V_сбл · (Nп · λ̇ + Nд · λ̈),\n"
            "где λ̈ ≈ (λ̇_t − λ̇_{t−dt}) / dt — численная оценка углового "
            "ускорения ЛВ. Дифференциальная часть упреждает ускорение цели "
            "и уменьшает промах при манёврах."
        )
        self._bind_help(self.navconst_d_label, navconst_d_help)
        self._bind_help(navconst_d_scale, navconst_d_help)

        ttk.Separator(left, orient="horizontal").grid(row=row, column=0, columnspan=2, sticky="ew", pady=6)
        row += 1

        err_container, err_body, err_header = self._make_collapsible(left, "Параметры анализа точности")
        err_container.grid(row=row, column=0, columnspan=2, sticky="ew")
        self._bind_help(err_header, "Параметры расчёта динамической и флюктуационной ошибок (Л8, С5). ЛКМ — свернуть/развернуть.")
        row += 1
        entry("jc", "J_Ц, м/с²", "0",
              "Нормальное (боковое) ускорение цели J_Ц. Используется в формуле "
              "установившейся динамической ошибки пропорционального наведения "
              "(С5.60): h_дин ≈ r · J_Ц / (V_сб · (N_0 − 2)).",
              parent=err_body)
        entry("gus1", "G_уш1(0), м²·с", "1e-4",
              "Удельная односторонняя спектральная плотность углового шума ВН, "
              "нормированная к единичному расстоянию: G_уш(0) = G_уш1(0)·r². "
              "Используется в формуле флюктуационной ошибки (С5.75, упрощ.): "
              "σ_h² = N_0 · G_уш1(0) / (4 · T_ук).",
              parent=err_body)
        entry("tuk", "T_ук, с", "0.3",
              "Постоянная времени контура (узла усиления). Согласно Л8/С5, для "
              "инерционной ракеты при безынерционной ГСН T_ук ≈ 0.2…0.4 с. "
              "Используется в формуле флюктуационной ошибки (С5.75).",
              parent=err_body)

        ttk.Separator(left, orient="horizontal").grid(row=row, column=0, columnspan=2, sticky="ew", pady=6)
        row += 1

        trajectory_row = row
        trajectory_container, trajectory_body, _ = self._make_collapsible(left, "Траектории")
        trajectory_container.grid(row=row, column=0, columnspan=2, sticky="ew")
        row = 0
        ttk.Label(trajectory_body, text="Память траекторий").grid(row=row, column=0, columnspan=2, sticky="w")
        row += 1

        self.save_history_var = tk.BooleanVar(value=False)
        save_history_cb = ttk.Checkbutton(trajectory_body, text="Сохранять предыдущую траекторию", variable=self.save_history_var)
        save_history_cb.grid(row=row, column=0, columnspan=2, sticky="w")
        self._bind_help(save_history_cb, "Перед новым построением или очисткой сохранять все рассчитанные точки текущей траектории. Просмотр назад не обрезает сохранённый расчёт. История хранится до закрытия программы.")
        row += 1

        self.show_history_var = tk.BooleanVar(value=False)
        show_history_cb = ttk.Checkbutton(trajectory_body, text="Показывать сохраненные траектории", variable=self.show_history_var, command=self._redraw_if_ready)
        show_history_cb.grid(row=row, column=0, columnspan=2, sticky="w")
        self._bind_help(show_history_cb, "Показывать сохранённые ранее траектории на графике поверх текущей. Не влияет на сам список — только на отрисовку.")
        row += 1

        ttk.Label(trajectory_body, text="Сохраненные траектории").grid(row=row, column=0, columnspan=2, sticky="w")
        row += 1
        self.history_listbox = tk.Listbox(trajectory_body, selectmode=tk.EXTENDED, height=6, exportselection=False)
        self.history_listbox.grid(row=row, column=0, columnspan=2, sticky="ew", pady=2)
        self.history_listbox.bind("<<ListboxSelect>>", lambda event: self._redraw_if_ready())
        self._bind_help(self.history_listbox, "Список сохранённых траекторий. Выбор подмножества фильтрует, какие из них рисовать (если ни одна не выбрана — рисуются все).")
        row += 1

        history_btns = self.history_buttons = ttk.Frame(trajectory_body)
        history_btns.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(2, 4))
        history_btns.columnconfigure(0, weight=1)
        history_btns.columnconfigure(1, weight=1)
        btn_del_sel = ttk.Button(history_btns, text="Удалить выбранные", command=self.delete_selected_history)
        btn_del_sel.grid(row=0, column=0, sticky="ew", padx=(0, 2))
        btn_del_all = ttk.Button(history_btns, text="Удалить все", command=self.clear_history)
        btn_del_all.grid(row=0, column=1, sticky="ew", padx=(2, 0))
        self._bind_help(btn_del_sel, "Удалить выбранные в списке сохранённые траектории.")
        self._bind_help(btn_del_all, "Удалить все сохранённые траектории.")
        self.btn_save_history = ttk.Button(history_btns, text="Сохранить текущую", command=self.save_current_history)
        self.btn_save_history.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        self._bind_help(self.btn_save_history, "Сохранить все уже рассчитанные точки и включить показ истории. Повторное сохранение обновляет эту запись. История хранится до закрытия программы.")
        row += 1

        history_color_label = ttk.Label(trajectory_body, text="Цвет сохраненной")
        history_color_label.grid(row=row, column=0, sticky="w", pady=2)
        self.history_color_var = tk.StringVar(value="серый")
        history_color_combo = ttk.Combobox(trajectory_body, textvariable=self.history_color_var, values=list(COLOR_MAP.keys()), state="readonly")
        history_color_combo.grid(row=row, column=1, sticky="ew", pady=2)
        color_help = "Цвет, которым будет нарисована следующая сохраняемая траектория (для отличия от текущей чёрно-красной)."
        self._bind_help(history_color_label, color_help)
        self._bind_help(history_color_combo, color_help)
        row += 1

        history_style_label = ttk.Label(trajectory_body, text="Тип линии")
        history_style_label.grid(row=row, column=0, sticky="w", pady=2)
        self.history_style_var = tk.StringVar(value="штриховая")
        history_style_combo = ttk.Combobox(trajectory_body, textvariable=self.history_style_var, values=list(STYLE_MAP.keys()), state="readonly")
        history_style_combo.grid(row=row, column=1, sticky="ew", pady=2)
        style_help = "Тип линии (сплошная, штриховая, штрихпунктирная, пунктирная) для следующей сохраняемой траектории."
        self._bind_help(history_style_label, style_help)
        self._bind_help(history_style_combo, style_help)
        row += 1

        ttk.Separator(trajectory_body, orient="horizontal").grid(row=row, column=0, columnspan=2, sticky="ew", pady=6)
        row += 1
        self.display_separator = ttk.Separator(left, orient="horizontal")
        self.display_separator.grid(row=trajectory_row + 1, column=0, columnspan=2, sticky="ew", pady=6)
        display_row = trajectory_row + 2
        row = display_row
        display_container, display_body, _ = self._make_collapsible(left, "Отображение на шаге")
        display_container.grid(row=row, column=0, columnspan=2, sticky="ew")
        row = 0
        self.show_xg_var = tk.BooleanVar(value=False)
        cb_xg = ttk.Checkbutton(display_body, text="Показывать Xg", variable=self.show_xg_var, command=self._redraw_if_ready)
        cb_xg.grid(row=row, column=0, columnspan=2, sticky="w")
        self._bind_help(cb_xg, "Продолжить локальную горизонтальную ось Xg через текущую точку ОУ до обеих границ графика.")
        row += 1
        self.show_yg_var = tk.BooleanVar(value=False)
        cb_yg = ttk.Checkbutton(display_body, text="Показывать Yg", variable=self.show_yg_var, command=self._redraw_if_ready)
        cb_yg.grid(row=row, column=0, columnspan=2, sticky="w")
        self._bind_help(cb_yg, "Продолжить локальную вертикальную ось Yg через текущую точку ОУ до границ графика.")
        row += 1
        self.show_epsilon_var = tk.BooleanVar(value=False)
        cb_eps = ttk.Checkbutton(display_body, text="Показывать угол ε", variable=self.show_epsilon_var, command=self._redraw_if_ready)
        cb_eps.grid(row=row, column=0, columnspan=2, sticky="w")
        self._bind_help(cb_eps, "Показывать дугу угла линии визирования ε (от оси OXg до направления на цель).")
        row += 1
        self.show_miss_var = tk.BooleanVar(value=False)
        cb_miss = ttk.Checkbutton(display_body, text="Показывать промах h", variable=self.show_miss_var, command=self._redraw_if_ready)
        cb_miss.grid(row=row, column=0, columnspan=2, sticky="w")
        self._bind_help(cb_miss, "Показывать мгновенный промах h на каждом шаге траектории. Формула:\n    h = d² · λ̇ / V_р,\nгде d — текущая дистанция, λ̇ — угловая скорость ЛВ, V_р — скорость ракеты.")
        row += 1
        self.show_h_dyn_var = tk.BooleanVar(value=False)
        cb_h_dyn = ttk.Checkbutton(display_body, text="Показывать h_дин (динамическая)", variable=self.show_h_dyn_var, command=self._redraw_if_ready)
        cb_h_dyn.grid(row=row, column=0, columnspan=2, sticky="w")
        self._bind_help(cb_h_dyn, (
            "Показывать установившуюся динамическую ошибку h_дин на каждом "
            "шаге (С5.60):\n    h_дин ≈ r · J_Ц / (V_сб · (N_0 − 2)).\n"
            "Считается только при N_0 > 2, V_сб > 0 и J_Ц > 0; иначе н/д."
        ))
        row += 1
        self.show_h_fluct_var = tk.BooleanVar(value=False)
        cb_h_fluct = ttk.Checkbutton(display_body, text="Показывать σ_h (флюктуационная)", variable=self.show_h_fluct_var, command=self._redraw_if_ready)
        cb_h_fluct.grid(row=row, column=0, columnspan=2, sticky="w")
        self._bind_help(cb_h_fluct, (
            "Показывать СКО флюктуационной ошибки σ_h на каждом шаге "
            "(С5.75, упрощ.):\n    σ_h = √(N_0 · G_уш1(0) / (4 · T_ук)).\n"
            "Считается при T_ук > 0 и G_уш1(0) > 0; иначе н/д."
        ))
        row += 1

        self.show_angles_var = tk.BooleanVar(value=False)
        angles_check = ttk.Checkbutton(display_body, text="Показывать углы метода", variable=self.show_angles_var,
                                      command=self._redraw_if_ready)
        angles_check.grid(row=row, column=0, columnspan=2, sticky="w")
        self._bind_help(angles_check, "Показывать дуги углов метода и их текущие значения в градусах в таблице.")
        row += 1
        self.show_velocity_lines_var = tk.BooleanVar(value=False)
        velocity_lines_check = ttk.Checkbutton(display_body, text="Пунктирные продолжения скоростей",
                                              variable=self.show_velocity_lines_var, command=self._redraw_if_ready)
        velocity_lines_check.grid(row=row, column=0, columnspan=2, sticky="w")
        self._bind_help(velocity_lines_check, "Продолжить векторы скоростей ОУ и ОС пунктирными лучами до края графика.")
        row += 1
        self.show_los_extension_var = tk.BooleanVar(value=False)
        los_check = ttk.Checkbutton(display_body, text="Продолжать линию визирования",
                                   variable=self.show_los_extension_var, command=self._redraw_if_ready)
        los_check.grid(row=row, column=0, columnspan=2, sticky="w")
        self._bind_help(los_check, "Продолжить текущую линию визирования пунктиром за ОУ и ОС до границ графика.")
        row = display_row + 1

        btns = self.navigation_bar = ttk.Frame(self.plot_toolbar)
        btns.grid(row=1, column=0, columnspan=2, sticky="ew")
        for i in range(5):
            btns.columnconfigure(i, weight=1)
        btn_build = ttk.Button(btns, text="Начать", command=self.build_trajectory)
        btn_build.grid(row=0, column=0, sticky="ew", padx=2)
        self.btn_prev = ttk.Button(btns, text="Назад", command=self.prev_step, state="disabled")
        self.btn_prev.grid(row=0, column=1, sticky="ew", padx=2)
        self.btn_next = ttk.Button(btns, text="Вперёд", command=self.next_step)
        self.btn_next.grid(row=0, column=2, sticky="ew", padx=2)
        self.btn_finish = ttk.Button(btns, text="Закончить", command=self.finish_trajectory)
        self.btn_finish.grid(row=0, column=3, sticky="ew", padx=2)
        btn_clear = ttk.Button(btns, text="Очистить", command=self.clear_all)
        btn_clear.grid(row=0, column=4, sticky="ew", padx=2)
        self._bind_help(btn_build, "Начать новое построение: показать только исходные положения. Кнопка «Вперёд» рассчитывает и добавляет один шаг.")
        self._bind_help(self.btn_prev, "Перейти на один дискретный шаг назад. Параметры шага и графика обновляются.")
        self._bind_help(self.btn_next, "Рассчитать и построить один следующий шаг. После «Назад» — показать ранее рассчитанный шаг. Масштаб подбирается автоматически.")
        self._bind_help(self.btn_finish, "Рассчитать оставшиеся шаги до критерия остановки и показать всю траекторию. Ctrl+= увеличивает шрифты; Ctrl+- уменьшает, Ctrl+0 возвращает исходный размер.")
        self._bind_help(btn_clear, "Очистить текущий результат и график. Сохранённые траектории при этом остаются — их удаляют отдельными кнопками.")
        row += 1

        self.info = tk.StringVar(value="Выберите метод, задайте исходные данные и постройте дискретную траекторию.")
        info_label = ttk.Label(left, textvariable=self.info, justify="left", wraplength=400)
        info_label.grid(row=row, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        self._bind_help(info_label, "Краткий итог последней симуляции: использованный метод, число дискретных точек, причина останова (контакт / расхождение / достигнут t_max).")
        row += 1

        ttk.Separator(left, orient="horizontal").grid(row=row, column=0, columnspan=2, sticky="ew", pady=8)
        row += 1
        step_container, step_body, _ = self._make_collapsible(left, "Параметры текущего шага")
        step_container.grid(row=row, column=0, columnspan=2, sticky="ew")
        self.step_info = tk.StringVar(value="Нет данных")
        step_info_label = ttk.Label(step_body, textvariable=self.step_info, justify="left", wraplength=400, relief="solid", padding=8)
        step_info_label.grid(row=0, column=0, columnspan=2, sticky="ew")
        self._bind_help(step_info_label, (
            "Параметры текущего дискретного шага:\n"
            "  t — модельное время; d — дистанция ОУ-цель;\n"
            "  ε — угол ЛВ от OXg; ϑ — курс ОУ; jц = ϑ − ε;\n"
            "  qр / qц — углы вектора скорости ОУ/цели относительно ЛВ;\n"
            "  ωε = λ̇ — угловая скорость ЛВ; λ̈ — её производная (только ПД);\n"
            "  h — мгновенный промах: h = d²·λ̇ / V_р;\n"
            "  V_сбл = −e_ЛВ · (V_ц − V_ОУ) — скорость сближения;\n"
            "  a_n — реализованная нормальная перегрузка;\n"
            "  Δ — невязка между требуемым и реализованным управлением."
        ))
        row += 1

        ttk.Separator(left, orient="horizontal").grid(row=row, column=0, columnspan=2, sticky="ew", pady=8)
        row += 1
        efficiency_container, efficiency_body, _ = self._make_collapsible(left, "Оценка эффективности")
        efficiency_container.grid(row=row, column=0, columnspan=2, sticky="ew")
        self.efficiency_info = tk.StringVar(value="Нет данных")
        efficiency_label = ttk.Label(efficiency_body, textvariable=self.efficiency_info, justify="left", wraplength=400, relief="solid", padding=8)
        efficiency_label.grid(row=0, column=0, columnspan=2, sticky="ew")
        self._bind_help(efficiency_label, (
            "Сводка эффективности по всей траектории:\n"
            "  Рейтинг: высокая (контакт) / низкая (расхождение) / не достигнута.\n"
            "  R_min — минимальная дистанция между ОУ и целью за весь полёт и время её достижения.\n"
            "  h_min, h_avg — минимальный и средний промах h по всем шагам.\n"
            "  a_n max — максимум реализованной нормальной перегрузки."
        ))

        self.plots_notebook = ttk.Notebook(right)
        self.plots_notebook.grid(row=1, column=0, sticky="nsew")

        trajectory_tab = ttk.Frame(self.plots_notebook)
        trajectory_tab.rowconfigure(0, weight=1)
        trajectory_tab.columnconfigure(0, weight=1)
        self.plots_notebook.add(trajectory_tab, text="Траектория")

        self.fig = Figure(figsize=(10, 8), dpi=100)
        self.ax = self.fig.add_axes([0.045, 0.08, 0.68, 0.84])
        self.table_ax = self.fig.add_axes([0.765, 0.12, 0.22, 0.76])
        self.ax.set_axis_off()
        self.table_ax.set_axis_off()
        self.canvas = FigureCanvasTkAgg(self.fig, master=trajectory_tab)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        self.canvas.mpl_connect("scroll_event", self._on_plot_scroll)
        self.canvas.mpl_connect("button_press_event", self._on_plot_button_press)
        self.canvas.mpl_connect("button_release_event", self._on_plot_button_release)
        self.canvas.mpl_connect("motion_notify_event", self._on_plot_motion)
        self.table_help = TableHelp(self)

        profile_tab = ttk.Frame(self.plots_notebook)
        profile_tab.rowconfigure(0, weight=1)
        profile_tab.columnconfigure(0, weight=1)
        self.plots_notebook.add(profile_tab, text="Перегрузка a_n(t) / промах h(t)")

        self.profile_fig = Figure(figsize=(10, 8), dpi=100)
        self.profile_fig.subplots_adjust(left=0.08, right=0.985, bottom=0.07, top=0.95, hspace=0.32)
        self.profile_ax_acc = self.profile_fig.add_subplot(2, 1, 1)
        self.profile_ax_miss = self.profile_fig.add_subplot(2, 1, 2, sharex=self.profile_ax_acc)
        self._reset_profile_axes()
        self.profile_canvas = FigureCanvasTkAgg(self.profile_fig, master=profile_tab)
        self.profile_canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

        self._sync_method_controls()

        def scroll_sidebar(event):
            if sidebar_canvas.yview() != (0.0, 1.0):
                if event.num in (4, 5):
                    units = -1 if event.num == 4 else 1
                else:
                    units = -int(event.delta / 120) if abs(event.delta) >= 120 else (-1 if event.delta > 0 else 1)
                sidebar_canvas.yview_scroll(units, "units")
            return "break"

        def bind_sidebar_scroll(widget):
            # Keep the native scrolling/selection behavior of nested controls.
            if not isinstance(widget, (tk.Text, tk.Listbox, ttk.Combobox)):
                for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
                    widget.bind(sequence, scroll_sidebar, add="+")
            for child in widget.winfo_children():
                bind_sidebar_scroll(child)

        bind_sidebar_scroll(sidebar)

    def _f(self, key):
        return float(self.vars[key].get().replace(",", ".").strip())

    def _bind_help(self, widget, text):
        widget.bind("<Button-3>", lambda event, t=text: self._show_help_popup(event, t))

    def _make_collapsible(self, parent, title, expanded=False):
        container = ttk.Frame(parent)
        container.columnconfigure(0, weight=1)
        body = ttk.Frame(container)
        body.columnconfigure(1, weight=1)
        arrow_var = tk.StringVar()
        state = {"expanded": bool(expanded)}

        def update_header():
            arrow = "▼" if state["expanded"] else "▶"
            arrow_var.set(f"{arrow}  {title}")

        def toggle(_event=None):
            state["expanded"] = not state["expanded"]
            if state["expanded"]:
                body.grid()
            else:
                body.grid_remove()
            update_header()

        header = ttk.Label(
            container,
            textvariable=arrow_var,
            cursor="hand2",
            font=(self.font_family, 10, "bold"),
        )
        header.grid(row=0, column=0, sticky="ew", pady=(2, 2))
        header.bind("<Button-1>", toggle)
        body.grid(row=1, column=0, sticky="ew")
        update_header()
        if not state["expanded"]:
            body.grid_remove()
        self._sections[title] = dict(container=container, body=body, header=header, state=state)
        return container, body, header

    def toggle_sidebar(self):
        self._sidebar_visible = not self._sidebar_visible
        if self._sidebar_visible:
            self.sidebar.grid()
            self.sidebar_toggle.configure(text="Скрыть настройки")
        else:
            self.sidebar.grid_remove()
            self.sidebar_toggle.configure(text="Показать настройки")
        self.canvas.draw_idle()

    def _show_help_popup(self, event, text):
        existing = getattr(self, "_help_popup", None)
        if existing is not None:
            try:
                existing.destroy()
            except tk.TclError:
                pass
            self._help_popup = None

        top = tk.Toplevel(self.winfo_toplevel())
        top.wm_overrideredirect(True)
        top.attributes("-topmost", True)
        border = tk.Frame(top, bg="#bda842")
        border.pack()
        lbl = tk.Label(
            border,
            text=text,
            justify="left",
            wraplength=460,
            bg="#fff8c8",
            fg="#222",
            padx=10,
            pady=8,
            font=(self.font_family, 9),
            anchor="w",
        )
        lbl.pack(fill="both", padx=1, pady=1)
        top.update_idletasks()
        x = int(event.x_root) + 12
        y = int(event.y_root) + 12
        screen_w = top.winfo_screenwidth()
        screen_h = top.winfo_screenheight()
        win_w = top.winfo_reqwidth()
        win_h = top.winfo_reqheight()
        if x + win_w > screen_w:
            x = max(0, screen_w - win_w - 4)
        if y + win_h > screen_h:
            y = max(0, screen_h - win_h - 4)
        top.geometry(f"+{x}+{y}")

        def dismiss(_event=None):
            try:
                top.destroy()
            except tk.TclError:
                pass

        top.bind("<Button-1>", dismiss)
        top.bind("<Button-3>", dismiss)
        border.bind("<Button-1>", dismiss)
        lbl.bind("<Button-1>", dismiss)
        top.bind_all("<Escape>", dismiss, add="+")
        self._help_popup = top

    def _sync_method_controls(self):
        method = self.method_var.get()
        if method in (PROPORTIONAL_METHOD, PD_METHOD):
            self.navconst_label.grid()
            self.navconst_frame.grid()
        else:
            self.navconst_label.grid_remove()
            self.navconst_frame.grid_remove()
        if method == PD_METHOD:
            self.navconst_d_label.grid()
            self.navconst_d_frame.grid()
        else:
            self.navconst_d_label.grid_remove()
            self.navconst_d_frame.grid_remove()
        if method == DIRECT_LEAD_METHOD:
            self.lead_angle_label.grid()
            self.lead_angle_entry.grid()
        else:
            self.lead_angle_label.grid_remove()
            self.lead_angle_entry.grid_remove()
        if hasattr(self, "method_description_text"):
            self._populate_description(method)

    def _create_description_text(self, parent):
        desc_frame = tk.Frame(parent, relief="solid", borderwidth=1, bg="#bda842")
        desc_frame.grid(row=0, column=0, sticky="ew")
        desc_frame.columnconfigure(0, weight=1)
        desc_frame.rowconfigure(0, weight=1)

        description_text = tk.Text(
            desc_frame,
            width=48,
            height=18,
            wrap="word",
            relief="flat",
            padx=8,
            pady=8,
            font=(self.font_family, 9),
            bg="#fffbf2",
            fg="#222",
            cursor="arrow",
            spacing1=2,
            spacing3=2,
        )
        description_text.grid(row=0, column=0, sticky="nsew", padx=1, pady=1)
        desc_scroll = ttk.Scrollbar(desc_frame, orient="vertical", command=description_text.yview)
        desc_scroll.grid(row=0, column=1, sticky="ns", padx=(0, 1), pady=1)
        description_text.configure(yscrollcommand=desc_scroll.set)
        description_text.tag_configure("title", font=(self.font_family, 10, "bold"), foreground="#1a4a8a", spacing3=4)
        description_text.tag_configure("subhead", font=(self.font_family, 9, "bold"), foreground="#444", spacing1=4, spacing3=2)
        description_text.tag_configure("caption", foreground="#555", font=(self.font_family, 8, "italic"), lmargin1=12, lmargin2=12)
        description_text.tag_configure("body", foreground="#222", lmargin1=0, lmargin2=0)
        description_text.tag_configure("bullet", foreground="#222", lmargin1=12, lmargin2=24)
        description_text.configure(state="disabled")
        return description_text

    def _render_formula(self, latex: str, fontsize: int = 12,
                        color: str = "#222", bg: str = "#fffbf2") -> tk.PhotoImage:
        fontsize += self._font_delta
        cache_key = (latex, fontsize, color, bg)
        cached = self._formula_cache.get(cache_key)
        if cached is not None:
            return cached
        fig = Figure(figsize=(8.0, 1.0), dpi=130)
        fig.patch.set_facecolor(bg)
        fig.text(0.02, 0.5, latex, fontsize=fontsize, color=color,
                 va="center", ha="left")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight",
                    pad_inches=0.06, facecolor=bg)
        data = base64.b64encode(buf.getvalue()).decode("ascii")
        photo = tk.PhotoImage(data=data)
        self._formula_cache[cache_key] = photo
        return photo

    def _populate_description(self, method: str) -> None:
        self._populate_info(self.method_description_text, METHOD_INFO.get(method), method)

    def _populate_info(self, txt, info, fallback_title="") -> None:
        txt.configure(state="normal")
        txt.delete("1.0", "end")

        if info is None:
            txt.insert("end", "Описание для метода не задано.", "body")
            txt.configure(state="disabled")
            return

        section = info.get("section", "")
        title = info.get("title", fallback_title)
        header = f"{section}. {title}" if section else title
        txt.insert("end", f"{header}\n", "title")

        definition = info.get("definition")
        if definition:
            txt.insert("end", "\nОпределение.\n", "subhead")
            txt.insert("end", f"{definition}\n", "body")

        formulas = info.get("formulas") or []
        if formulas:
            txt.insert("end", "\nФормулы:\n", "subhead")
            for latex, caption in formulas:
                try:
                    img = self._render_formula(latex)
                    txt.image_create("end", image=img, padx=6, pady=2)
                    txt.insert("end", "\n")
                except Exception:
                    txt.insert("end", f"{latex}\n", "body")
                if caption:
                    txt.insert("end", f"{caption}\n", "caption")

        notes = info.get("notes")
        if notes:
            txt.insert("end", "\nПримечания.\n", "subhead")
            txt.insert("end", f"{notes}\n", "body")

        advantages = info.get("advantages") or []
        if advantages:
            txt.insert("end", "\nДостоинства:\n", "subhead")
            for item in advantages:
                txt.insert("end", f"• {item}\n", "bullet")

        disadvantages = info.get("disadvantages") or []
        if disadvantages:
            txt.insert("end", "\nНедостатки:\n", "subhead")
            for item in disadvantages:
                txt.insert("end", f"• {item}\n", "bullet")

        txt.configure(state="disabled")

    def _result_display_name(self):
        if self.result is None:
            return ""
        params = self.result.states[0].params
        if self.result.method == PROPORTIONAL_METHOD:
            return f"{self.result.method}, N={params['nav_const']:.2f}"
        if self.result.method == PD_METHOD:
            return f"{self.result.method}, Nп={params['nav_const_p']:.2f}, Nд={params['nav_const_d']:.2f}"
        if self.result.method == DIRECT_LEAD_METHOD:
            lead = params['lead_angle_deg']
            return f"{self.result.method}, ψ={lead:.2f}°"
        return self.result.method

    def _compute_efficiency(self):
        if self.result is None or not self.result.states:
            self.efficiency = None
            self.efficiency_info.set("Нет данных")
            return

        visible_states = self.result.states[:self.current_step + 1]
        distances = np.array([state.distance for state in visible_states], dtype=float)
        miss_values = np.array([state.params.get("miss_abs", np.nan) for state in visible_states], dtype=float)
        acc_values = np.array([abs(state.params.get("normal_acc_real", np.nan)) for state in visible_states], dtype=float)

        min_distance_idx = int(np.nanargmin(distances))
        finite_miss = miss_values[np.isfinite(miss_values)]
        finite_acc = acc_values[np.isfinite(acc_values)]

        h_min = float(np.nanmin(finite_miss)) if finite_miss.size else None
        h_avg = float(np.nanmean(finite_miss)) if finite_miss.size else None
        a_max = float(np.nanmax(finite_acc)) if finite_acc.size else None

        finished = self._session.done and self.current_step == len(self.result.states) - 1
        if not finished:
            rating = "расчёт продолжается"
            outcome = "построена только текущая часть траектории"
        elif self.result.hit:
            rating = "высокая"
            outcome = f"контакт, t = {self.result.hit_time:.2f} с"
        elif self.result.stopped_by_divergence:
            rating = "низкая"
            outcome = "расхождение"
        else:
            rating = "не достигнута"
            outcome = self.result.stop_reason

        self.efficiency = {
            "min_distance_idx": min_distance_idx,
            "min_distance": float(distances[min_distance_idx]),
            "min_distance_time": float(self.result.states[min_distance_idx].time),
            "h_min": h_min,
            "h_avg": h_avg,
            "a_max": a_max,
            "rating": rating,
            "outcome": outcome,
        }

        a_line = "a_n max = нет данных" if a_max is None else f"a_n max = {a_max:.2f} м/с²"
        h_min_line = "h_min = нет данных" if h_min is None else f"h_min = {h_min:.2f} м"
        h_avg_line = "h_avg = нет данных" if h_avg is None else f"h_avg = {h_avg:.2f} м"
        self.efficiency_info.set(
            f"Эффективность: {rating}\n"
            f"Итог: {outcome}\n"
            f"R_min = {distances[min_distance_idx]:.2f} м при t = {self.result.states[min_distance_idx].time:.2f} с\n"
            f"{h_min_line}\n"
            f"{h_avg_line}\n"
            f"{a_line}"
        )

    def _redraw_if_ready(self):
        self._draw_step(self.current_step)

    def _on_plot_scroll(self, event):
        if (self.result is None and not self._visible_history()) or event.inaxes != self.ax or event.xdata is None or event.ydata is None:
            return
        new_zoom = float(np.clip(self._plot_zoom * (1.2 if event.button == "up" else 1 / 1.2), .2, 8.))
        scale = self._plot_zoom / new_zoom
        self._plot_zoom = new_zoom
        self._pan_start = None
        xlim = self.ax.get_xlim()
        ylim = self.ax.get_ylim()
        x_span = (xlim[1] - xlim[0]) * scale
        y_span = (ylim[1] - ylim[0]) * scale
        rel_x = (event.xdata - xlim[0]) / (xlim[1] - xlim[0])
        rel_y = (event.ydata - ylim[0]) / (ylim[1] - ylim[0])
        self.ax.set_xlim(event.xdata - x_span * rel_x, event.xdata + x_span * (1.0 - rel_x))
        self.ax.set_ylim(event.ydata - y_span * rel_y, event.ydata + y_span * (1.0 - rel_y))
        scale_drawing(self.ax, self._plot_zoom, self._font_delta)
        self.canvas.draw_idle()

    def _on_plot_button_press(self, event):
        if event.inaxes != self.ax or event.button != 1 or event.x is None or event.y is None:
            return
        # Freeze the transform before changing limits. Data coordinates from the
        # next mouse event already use the moved view and cause feedback jitter.
        self._pan_start = {
            "pixel": np.array([event.x, event.y], dtype=float),
            "inverse": self.ax.transData.inverted().frozen(),
            "xlim": np.array(self.ax.get_xlim()),
            "ylim": np.array(self.ax.get_ylim()),
        }

    def _on_plot_button_release(self, event):
        if event.button == 1:
            self._pan_start = None
            self.canvas.draw_idle()

    def _on_plot_motion(self, event):
        if self._pan_start is None or event.x is None or event.y is None:
            return
        pan = self._pan_start
        inverse = pan["inverse"]
        shift = inverse.transform([event.x, event.y]) - inverse.transform(pan["pixel"])
        self.ax.set_xlim(pan["xlim"] - shift[0])
        self.ax.set_ylim(pan["ylim"] - shift[1])
        self.canvas.draw_idle()

    def _update_nav_buttons(self):
        self.btn_save_history.configure(state=("normal" if self.result is not None and not self._finishing else "disabled"))
        self.btn_prev.configure(state=("normal" if not self._finishing and self.result is not None and self.current_step > 0 else "disabled"))
        can_advance = not self._finishing and (self.result is None or self.current_step < len(self.result.states) - 1
                                              or not self._session.done)
        self.btn_next.configure(state=("normal" if can_advance else "disabled"))
        self.btn_finish.configure(state=("normal" if can_advance else "disabled"))

    def _refresh_history_listbox(self, selected_indices=None):
        if not hasattr(self, "history_listbox"):
            return
        if selected_indices is None:
            selected_indices = set(self.history_listbox.curselection())
        self.history_listbox.delete(0, tk.END)
        for i, h in enumerate(self.history, start=1):
            self.history_listbox.insert(tk.END, f"H{i}. {h['method']} — {h['missile'].shape[0]} точек")
        if self.history:
            if selected_indices:
                for idx in sorted(selected_indices):
                    if 0 <= idx < len(self.history):
                        self.history_listbox.selection_set(idx)
            else:
                self.history_listbox.selection_set(0, tk.END)

    def _selected_history_indices(self):
        if not hasattr(self, "history_listbox"):
            return []
        return list(map(int, self.history_listbox.curselection()))

    def _store_current_history(self, force=False):
        if not force and not self.save_history_var.get():
            return False
        if self.result is None or not self.result.states:
            return False
        # Save the calculated run, even when the user is viewing an earlier step.
        missile, target, times, _ = make_step_arrays(self.result)
        snapshot = {
            "method": self._result_display_name(),
            "missile": missile.copy(),
            "target": target.copy(),
            "times": times.copy(),
            "color": COLOR_MAP[self.history_color_var.get()],
            "style": STYLE_MAP[self.history_style_var.get()],
        }
        selected = set(self._selected_history_indices())
        index = next((i for i, entry in enumerate(self.history)
                      if entry is self._saved_history_entry), None)
        if index is None:
            used_colors = {entry["color"] for entry in self.history}
            if snapshot["color"] in used_colors:
                palette = ("#0072b2", "#009e73", "#cc79a7", "#e69f00", "#56b4e9", "#6a3d9a")
                snapshot["color"] = next((color for color in palette if color not in used_colors),
                                         palette[len(self.history) % len(palette)])
            self.history.append(snapshot)
            self._saved_history_entry = snapshot
            index = len(self.history) - 1
        else:
            snapshot["color"] = self._saved_history_entry["color"]
            self._saved_history_entry.update(snapshot)
        # Keep existing selections and make the newly saved run visible too.
        selected.add(index)
        self._refresh_history_listbox(selected)
        return True

    def save_current_history(self):
        if self._finishing:
            return
        if self._store_current_history(force=True):
            self.show_history_var.set(True)
            self._redraw_if_ready()

    def _visible_history(self):
        if not self.show_history_var.get():
            return []
        selected = set(self._selected_history_indices())
        return [(i, entry) for i, entry in enumerate(self.history)
                if not selected or i in selected]

    def build_trajectory(self):
        try:
            parameters = {key: self._f(key) for key in self.vars}
            if not all(np.isfinite(value) for value in parameters.values()):
                raise ValueError("Введите конечные числовые значения параметров.")
            if parameters["dt"] <= 0 or parameters["tmax"] < 0:
                raise ValueError("Шаг dt должен быть положительным, t_max — неотрицательным.")
            if any(parameters[key] < 0 for key in ("mspeed", "tspeed", "man", "hit")):
                raise ValueError("Скорости, предел ускорения и радиус контакта должны быть неотрицательными.")
            common = (
                vec(parameters["mx"], parameters["mz"]), parameters["mspeed"], from_deg(parameters["mcourse"]),
                vec(parameters["tx"], parameters["tz"]), parameters["tspeed"], from_deg(parameters["tcourse"]),
                vec(parameters["windx"], parameters["windz"]), parameters["dt"], parameters["tmax"],
                parameters["hit"], parameters["man"],
            )
            method = self.method_var.get()
            functions = {
                "Прямой метод": simulate_direct_discrete,
                DIRECT_LEAD_METHOD: simulate_direct_lead_discrete,
                PURSUIT_METHOD: simulate_pursuit_discrete,
                "Параллельное сближение": simulate_parallel_discrete,
                PROPORTIONAL_METHOD: simulate_proportional_discrete,
                PD_METHOD: simulate_pd_discrete,
            }
            extra = ()
            if method == DIRECT_LEAD_METHOD:
                extra = (float(self.lead_angle_var.get().replace(",", ".").strip()),)
            elif method == PD_METHOD:
                extra = (self.navconst_var.get(), self.navconst_d_var.get())
            elif method == PROPORTIONAL_METHOD:
                if self.navconst_var.get() >= 19.999:
                    method = "Параллельное сближение"
                else:
                    extra = (self.navconst_var.get(),)
            if not all(np.isfinite(value) for value in extra):
                raise ValueError("Введите конечные числовые значения коэффициентов.")
            session = functions[method](*common, *extra, incremental=True)
            session.advance()  # Only t = 0; no future trajectory is calculated.
            self._cancel_finish()
            self._store_current_history()
            self._session = session
            self._saved_history_entry = None
            self._run_parameters = parameters
            self.result = session.result
            self.current_step = 0
            self._refresh_calculated_view()
        except Exception as exc:
            messagebox.showerror("Ошибка", str(exc))

    def _refresh_calculated_view(self):
        self.sampled_missile, self.sampled_target, self.sampled_times, self.sampled_state_idx = make_step_arrays(self.result)
        self._draw_step(self.current_step)
        self._update_nav_buttons()
        at_end = self._session.done and self.current_step == len(self.result.states) - 1
        status = f"Останов: {self.result.stop_reason}." if at_end else "Для следующего шага нажмите «Вперёд»."
        self.info.set(f"{self.result.method}. Шаг {self.current_step}, t = {self.sampled_times[self.current_step]:.2f} с. {status}")

    def _set_view_limits(self, extra_points=()):
        groups = []
        has_current = self.sampled_missile is not None and self.sampled_target is not None
        if has_current:
            end = self.current_step + 1
            if self.autoscale_var.get():
                groups = [self.sampled_missile[max(0, end - 3):end], self.sampled_target[end - 1:end]]
            else:
                groups = [self.sampled_missile[:end], self.sampled_target[:end], np.zeros((1, 2))]
        if len(extra_points):
            groups.append(np.array(extra_points))
        if not has_current or not self.autoscale_var.get():
            for _, entry in self._visible_history():
                groups += [entry["missile"], entry["target"]]
        if not groups:
            return
        allp = np.vstack(groups)
        lower, upper = np.min(allp, axis=0), np.max(allp, axis=0)
        span = max(float(np.max(upper - lower)), 1.0)
        padding = span * .14
        self.ax.set_xlim(lower[0] - padding, upper[0] + padding)
        self.ax.set_ylim(lower[1] - padding, upper[1] + padding)

    def _draw_history(self):
        for index, entry in self._visible_history():
            number = index + 1
            label = f"H{number}: {entry['method']}"
            self.ax.plot(entry["missile"][:, 0], entry["missile"][:, 1],
                         color=entry["color"], linestyle=entry["style"], linewidth=1.5,
                         zorder=4, marker="." if len(entry["missile"]) == 1 else None,
                         label=f"ОУ — {label}")
            self.ax.plot(entry["target"][:, 0], entry["target"][:, 1],
                         color="#d11919", linestyle="--", linewidth=2., zorder=5,
                         marker="." if len(entry["target"]) == 1 else None,
                         label=f"Цель — H{number}")
            endpoint = entry["missile"][-1]
            self.ax.annotate(label, xy=endpoint, xytext=(12, 18 + 18 * (index % 4)),
                             textcoords="offset points", color=entry["color"], fontsize=8,
                             bbox=dict(facecolor="white", edgecolor=entry["color"], alpha=.9, pad=2),
                             arrowprops=dict(arrowstyle="-", color=entry["color"], lw=.6),
                             zorder=12)

    def _reset_profile_axes(self):
        self.profile_ax_acc.clear()
        configure_plot_ticks(self.profile_ax_acc)
        self.profile_ax_acc.set_title("Нормальная перегрузка a_n(t)")
        self.profile_ax_acc.set_ylabel("|a_n|, м/с²")
        self.profile_ax_acc.grid(True, alpha=0.45)
        self.profile_ax_miss.clear()
        configure_plot_ticks(self.profile_ax_miss)
        self.profile_ax_miss.set_title("Мгновенный промах h(t)")
        self.profile_ax_miss.set_xlabel("t, с")
        self.profile_ax_miss.set_ylabel("|h|, м")
        self.profile_ax_miss.grid(True, alpha=0.45)

    def _draw_profile_plots(self):
        self._reset_profile_axes()
        if self.result is None or not self.result.states:
            self.profile_ax_acc.text(0.5, 0.5, "Нет данных", transform=self.profile_ax_acc.transAxes,
                                     ha="center", va="center", color="#888", fontsize=11)
            self.profile_ax_miss.text(0.5, 0.5, "Нет данных", transform=self.profile_ax_miss.transAxes,
                                      ha="center", va="center", color="#888", fontsize=11)
            self.profile_canvas.draw_idle()
            self._scale_figure_fonts(self.profile_fig)
            return

        visible_states = self.result.states[:self.current_step + 1]
        times = np.array([s.time for s in visible_states], dtype=float)
        acc = np.array([abs(s.params.get("normal_acc_real", np.nan)) for s in visible_states], dtype=float)
        miss = np.array([abs(s.params.get("miss_abs", np.nan)) for s in visible_states], dtype=float)

        cur_time = None
        if self.sampled_state_idx is not None and 0 <= self.current_step < len(self.sampled_state_idx):
            cur_time = float(self.result.states[self.sampled_state_idx[self.current_step]].time)

        ax = self.profile_ax_acc
        if np.any(np.isfinite(acc)):
            a_max = float(np.nanmax(acc))
            a_max_idx = int(np.nanargmax(acc))
            ax.plot(times, acc, color="#2ca02c", linewidth=1.6, label="|a_n|")
            ax.axhline(a_max, color="#d62728", linestyle="--", linewidth=1.0,
                       label=f"max |a_n| = {a_max:.2f} м/с² @ t = {times[a_max_idx]:.2f} с")
            ax.scatter([times[a_max_idx]], [acc[a_max_idx]], color="#d62728", s=28, zorder=5)
            if cur_time is not None:
                ax.axvline(cur_time, color="#444", linewidth=0.9, alpha=0.6,
                           label=f"текущий шаг (t = {cur_time:.2f} с)")
            ax.legend(loc="best", fontsize=8)
        else:
            ax.text(0.5, 0.5, "Перегрузка не рассчитана для выбранного метода",
                    transform=ax.transAxes, ha="center", va="center", color="#888", fontsize=10)

        ax = self.profile_ax_miss
        if np.any(np.isfinite(miss)):
            h_min = float(np.nanmin(miss))
            h_min_idx = int(np.nanargmin(miss))
            h_max = float(np.nanmax(miss))
            ax.plot(times, miss, color="#1f77b4", linewidth=1.6, label="|h|")
            ax.axhline(h_min, color="#2ca02c", linestyle="--", linewidth=1.0,
                       label=f"min |h| = {h_min:.2f} м @ t = {times[h_min_idx]:.2f} с")
            ax.scatter([times[h_min_idx]], [miss[h_min_idx]], color="#2ca02c", s=28, zorder=5)
            if cur_time is not None:
                ax.axvline(cur_time, color="#444", linewidth=0.9, alpha=0.6,
                           label=f"текущий шаг (t = {cur_time:.2f} с)")
            if h_max > 0 and h_max / max(h_min, 1e-9) > 50:
                ax.set_yscale("log")
                ax.yaxis.set_major_formatter(GostLogFormatter())
                ax.yaxis.set_minor_formatter(NullFormatter())
            ax.legend(loc="best", fontsize=8)
        else:
            ax.text(0.5, 0.5, "Нет данных о промахе", transform=ax.transAxes,
                    ha="center", va="center", color="#888", fontsize=10)

        self._scale_figure_fonts(self.profile_fig)
        self.profile_canvas.draw_idle()

    def _read_float(self, key, default=0.0):
        var = self.vars.get(key)
        if var is None:
            return float(default)
        text = str(var.get()).replace(",", ".").strip()
        if not text:
            return float(default)
        try:
            return float(text)
        except ValueError:
            return float(default)

    def _compute_step_errors(self, state):
        """Compute steady-state dynamic miss (С5.60) and fluctuation σ_h (С5.75, упрощ.).

        Returns (h_dyn, sigma_h); either may be None if formula is not applicable
        (N_0 ≤ 2, V_сб ≤ 0, J_Ц ≤ 0, T_ук ≤ 0, G_уш1(0) ≤ 0).
        """
        jc = self._read_float("jc", 0.0)
        gus1 = self._read_float("gus1", 0.0)
        tuk = self._read_float("tuk", 0.0)
        n0 = float(state.params.get("nav_const", state.params.get("nav_const_p", self.navconst_var.get())))

        r = float(state.distance)
        v_close = float(state.params.get("closing_speed", 0.0))
        if v_close <= 1e-9:
            rel = state.target_ground_vel - state.missile_ground_vel
            d = norm(state.target_pos - state.missile_pos)
            if d > 1e-9:
                los_unit = (state.target_pos - state.missile_pos) / d
                v_close = -float(np.dot(los_unit, rel))

        h_dyn = None
        if n0 > 2.0 + 1e-9 and v_close > 1e-9 and jc > 0.0:
            h_dyn = r * jc / (v_close * (n0 - 2.0))

        sigma_h = None
        if tuk > 1e-9 and gus1 > 0.0 and n0 > 0.0:
            sigma_h = float(np.sqrt(n0 * gus1 / (4.0 * tuk)))

        return h_dyn, sigma_h

    def _format_step_errors(self, state):
        """Return text block with h_дин / σ_h lines according to current checkboxes."""
        lines = []
        show_dyn = getattr(self, "show_h_dyn_var", None)
        show_fluct = getattr(self, "show_h_fluct_var", None)
        if (show_dyn is None or not show_dyn.get()) and (show_fluct is None or not show_fluct.get()):
            return ""
        h_dyn, sigma_h = self._compute_step_errors(state)
        if show_dyn is not None and show_dyn.get():
            if h_dyn is None:
                lines.append("h_дин = н/д (требуется N_0>2, V_сб>0, J_Ц>0)")
            else:
                lines.append(f"h_дин = {h_dyn:.2f} м  (С5.60)")
        if show_fluct is not None and show_fluct.get():
            if sigma_h is None:
                lines.append("σ_h = н/д (требуется T_ук>0, G_уш1(0)>0)")
            else:
                lines.append(f"σ_h = {sigma_h:.2f} м  (С5.75)")
        return "\n".join(lines)

    def _draw_step(self, step_idx):
        self._plot_zoom = 1.0
        if self.result is None:
            draw_trajectory(self)
            self.canvas.draw_idle()
            return
        self.current_step = max(0, min(step_idx, len(self.result.states) - 1))
        self._pan_start = None
        self._compute_efficiency()
        draw_trajectory(self)
        self.canvas.draw_idle()
        self._draw_profile_plots()

    def next_step(self):
        if self._finishing:
            return
        if self.result is None:
            self.build_trajectory()
            if self.result is None:
                return
        if self.current_step < len(self.result.states) - 1:
            self.current_step += 1
        elif not self._session.done:
            self.result = self._session.advance()
            self.current_step = len(self.result.states) - 1
        self._refresh_calculated_view()

    def prev_step(self):
        if not self._finishing and self.result is not None and self.current_step > 0:
            self.current_step -= 1
            self._refresh_calculated_view()

    def finish_trajectory(self):
        if self._finishing:
            return
        if self.result is None:
            self.build_trajectory()
            if self.result is None:
                return
        if self._session.done:
            self.current_step = len(self.result.states) - 1
            self._refresh_calculated_view()
            return
        self._finishing = True
        self._update_nav_buttons()
        self._finish_after = self.after(0, self._finish_chunk)

    def _finish_chunk(self):
        self._finish_after = None
        if not self._finishing:
            return
        try:
            deadline = time.perf_counter() + .02
            for _ in range(250):
                self.result = self._session.advance()
                if self._session.done or time.perf_counter() >= deadline:
                    break
            if self._session.done:
                self._finishing = False
                self.current_step = len(self.result.states) - 1
                self._refresh_calculated_view()
            else:
                self.info.set(f"Расчёт до конца: {len(self.result.states)} точек…")
                self._finish_after = self.after(1, self._finish_chunk)
        except Exception as exc:
            self._finishing = False
            self._update_nav_buttons()
            messagebox.showerror("Ошибка", str(exc))

    def _cancel_finish(self):
        if self._finish_after is not None:
            self.after_cancel(self._finish_after)
            self._finish_after = None
        self._finishing = False

    def _scale_figure_fonts(self, figure):
        texts = figure.findobj(match=Text)
        # Table cell text is not included in Figure.findobj on all versions.
        texts.extend(cell.get_text() for ax in figure.axes for table in ax.tables
                     for cell in table.get_celld().values())
        for text in texts:
            if not hasattr(text, '_base_point_size'):
                text._base_point_size = text.get_fontsize()
            text.set_fontsize(max(5, text._base_point_size + self._font_delta))

    def _change_font_size(self, change=0, reset=False):
        delta = 0 if reset else max(-2, min(8, self._font_delta + change))
        if delta == self._font_delta:
            return "break"
        xlim, ylim = self.ax.get_xlim(), self.ax.get_ylim()
        zoom = self._plot_zoom
        self._font_scale.set_delta(delta)
        self._font_delta = delta
        self._formula_cache.clear()
        self._populate_description(self.method_var.get())
        self._populate_info(self.time_step_description_text, TIME_STEP_INFO)
        self._draw_step(self.current_step)
        self.ax.set_xlim(xlim)
        self.ax.set_ylim(ylim)
        self._plot_zoom = zoom
        scale_drawing(self.ax, zoom, self._font_delta)
        self.canvas.draw_idle()
        return "break"

    def delete_selected_history(self):
        selected = self._selected_history_indices()
        if not selected:
            return
        for idx in sorted(selected, reverse=True):
            if 0 <= idx < len(self.history):
                del self.history[idx]
        # All selected entries were removed; show the surviving runs together.
        self._refresh_history_listbox([])
        self._redraw_if_ready()

    def clear_history(self):
        self.history.clear()
        self._saved_history_entry = None
        self._refresh_history_listbox()
        self._redraw_if_ready()

    def clear_all(self):
        self._cancel_finish()
        self._store_current_history()
        self._saved_history_entry = None
        self._plot_zoom = 1.0
        self.result = None
        self._session = None
        self._run_parameters = {}
        self.sampled_missile = None
        self.sampled_target = None
        self.sampled_times = None
        self.sampled_state_idx = None
        self.current_step = 0
        self.efficiency = None
        self._pan_start = None
        draw_trajectory(self)
        self.canvas.draw_idle()
        self._draw_profile_plots()
        self._update_nav_buttons()
        self.info.set("Очищено. Введите данные и постройте новую траекторию.")
        self.step_info.set("Нет данных")
        self.efficiency_info.set("Нет данных")
