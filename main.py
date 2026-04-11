import json
import os
import tkinter as tk
from tkinter import messagebox

from capture import list_monitors, capture_region, read_bead_plate
from predictor import (predict, get_stats, record_outcome,
                       get_accuracy_str, get_streak_info, get_strategy_stats)

CONFIG_FILE = os.path.join(os.path.dirname(__file__), 'config.json')

DEFAULTS = {
    'monitor_index':    2,
    'bead_region':      None,
    'grid_cols':        18,
    'refresh_ms':       1500,
    'overlay_geometry': '500x600+10+100'
}

BG       = '#1a1a2e'
FG       = '#e0e0e0'
RED      = '#e94560'
BLUE     = '#5b9bd5'
GREEN    = '#44cc77'
ACCENT   = '#16213e'
BTN_FG   = '#aaaaaa'
GOLD     = '#f5c542'
WAVE_BG  = '#0a1a0a'
CHOP_BG  = '#0a0a1a'


# ── config helpers ─────────────────────────────────────────────────────────────
def load_config():
    cfg = dict(DEFAULTS)
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, encoding='utf-8') as f:
                cfg.update(json.load(f))
        except Exception:
            pass
    return cfg


def save_config(cfg):
    with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
        json.dump(cfg, f, indent=2)


# ── region selector ────────────────────────────────────────────────────────────
def select_bead_region(monitor, parent=None):
    result  = {}
    mon_w   = monitor['width']
    mon_h   = monitor['height']
    mon_x   = monitor['left']
    mon_y   = monitor['top']

    if parent is not None:
        root = tk.Toplevel(parent)
        root.withdraw()
    else:
        root = tk.Tk()

    root.overrideredirect(True)
    root.geometry(f'{mon_w}x{mon_h}+{mon_x}+{mon_y}')
    root.attributes('-alpha', 0.35)
    root.attributes('-topmost', True)
    root.configure(bg='black')
    root.deiconify()

    canvas = tk.Canvas(root, bg='black', cursor='crosshair',
                       highlightthickness=0)
    canvas.pack(fill='both', expand=True)

    canvas.create_text(mon_w // 2, 30,
                       text='Drag a rectangle over the BEAD PLATE, then release.',
                       fill='white', font=('Arial', 14, 'bold'))
    canvas.create_text(mon_w // 2, 58,
                       text='Press ESC to cancel.',
                       fill='#aaaaaa', font=('Arial', 11))

    state = {'start': None, 'rect': None}

    def on_press(e):
        state['start'] = (e.x, e.y)
        if state['rect']:
            canvas.delete(state['rect'])

    def on_drag(e):
        if state['start']:
            x0, y0 = state['start']
            if state['rect']:
                canvas.delete(state['rect'])
            state['rect'] = canvas.create_rectangle(
                x0, y0, e.x, e.y,
                outline='#00ff88', width=2, fill='')

    def close_root():
        root.grab_release()
        root.destroy()

    def on_release(e):
        if state['start']:
            x0, y0 = state['start']
            x1, y1 = e.x, e.y
            left   = mon_x + min(x0, x1)
            top    = mon_y + min(y0, y1)
            width  = abs(x1 - x0)
            height = abs(y1 - y0)
            if width > 10 and height > 10:
                result['region'] = (left, top, width, height)
            close_root()

    def on_escape(e):
        close_root()

    canvas.bind('<ButtonPress-1>',   on_press)
    canvas.bind('<B1-Motion>',       on_drag)
    canvas.bind('<ButtonRelease-1>', on_release)
    root.bind('<Escape>',            on_escape)

    if parent is not None:
        root.grab_set()
        parent.wait_window(root)
    else:
        root.mainloop()

    return result.get('region', None)


def setup_wizard(cfg, parent=None):
    monitors = list_monitors()
    if not monitors:
        messagebox.showerror('Error', 'No monitors detected.')
        return cfg

    idx     = cfg.get('monitor_index', 2) - 1
    idx     = max(0, min(idx, len(monitors) - 1))
    monitor = monitors[idx]

    region = select_bead_region(monitor, parent=parent)
    if region:
        cfg['bead_region'] = list(region)
        save_config(cfg)
    return cfg


# ── main overlay ───────────────────────────────────────────────────────────────
class BaccaratMonitor(tk.Tk):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        self._last_pred_key     = None
        self._last_active_strats = []
        self._last_result_text  = ''
        self._last_result_color = FG
        self._result_recorded   = False
        self._pulse_phase       = 0      # for wave pulse animation
        self._pulse_job         = None

        self.overrideredirect(True)
        self.attributes('-topmost', True)
        self.attributes('-alpha', 0.92)
        self.configure(bg=BG)

        geo = cfg.get('overlay_geometry', '')
        if '+' not in geo:
            self.geometry('500x600+10+100')
        else:
            pos = '+' + geo.split('+', 1)[1]
            self.geometry(f'500x600{pos}')

        self.lift()
        self.focus_force()
        self.update()

        self._build_ui()
        self._drag_data = {}

    def _build_ui(self):
        # ── Title / drag bar ──
        title_bar = tk.Frame(self, bg='#050510', height=52, cursor='fleur')
        title_bar.pack(fill='x')
        title_bar.pack_propagate(False)

        title_canvas = tk.Canvas(title_bar, bg='#050510',
                                 height=52, highlightthickness=0,
                                 cursor='fleur')
        title_canvas.pack(side='left', fill='both', expand=True)

        def _draw_neon_title(event=None):
            title_canvas.delete('all')
            cx  = title_canvas.winfo_width() // 2
            cy  = 28
            txt = 'BACCARAT MONITOR'
            font = ('Consolas', 16, 'bold')
            for offset in [4, 3]:
                for dx in [-offset, 0, offset]:
                    for dy in [-offset, 0, offset]:
                        title_canvas.create_text(cx+dx, cy+dy, text=txt,
                            font=font, fill='#003300')
            for offset in [2]:
                for dx in [-offset, 0, offset]:
                    for dy in [-offset, 0, offset]:
                        title_canvas.create_text(cx+dx, cy+dy, text=txt,
                            font=font, fill='#007700')
            for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
                title_canvas.create_text(cx+dx, cy+dy, text=txt,
                    font=font, fill='#00cc44')
            title_canvas.create_text(cx, cy, text=txt,
                font=font, fill='#39ff14')

        title_canvas.bind('<Configure>', _draw_neon_title)

        tk.Button(title_bar, text=' X ', bg='#3a1a22', fg='#ff5566',
                  relief='flat', bd=0, font=('Consolas', 11, 'bold'),
                  activebackground=RED, activeforeground='white',
                  cursor='hand2',
                  command=self.quit_app).pack(side='right', padx=8, pady=10)

        for w in (title_bar, title_canvas):
            w.bind('<ButtonPress-1>',   self._drag_start)
            w.bind('<B1-Motion>',       self._drag_motion)
            w.bind('<ButtonRelease-1>', self._drag_end)

        # ── Prediction ──
        self.pred_label = tk.Label(self, text='WAITING',
                                   bg=BG, fg='#444466',
                                   font=('Consolas', 48, 'bold'))
        self.pred_label.pack(pady=(10, 2))

        # ── Confidence bar ──
        bar_frame = tk.Frame(self, bg=BG)
        bar_frame.pack(fill='x', padx=20)
        self.bar_canvas = tk.Canvas(bar_frame, bg='#0d0d1a',
                                    height=30, highlightthickness=0)
        self.bar_canvas.pack(fill='x')

        self.conf_label = tk.Label(self, text='',
                                   bg=BG, fg='#bbbbbb',
                                   font=('Consolas', 10))
        self.conf_label.pack()

        # ── Reason ──
        self.reason_label = tk.Label(self, text='',
                                     bg=BG, fg='#aaaadd',
                                     font=('Consolas', 10),
                                     wraplength=380)
        self.reason_label.pack(pady=(3, 0))

        # ── Last result feedback ──
        self.result_label = tk.Label(self, text='-- awaiting result --',
                                     bg=BG, fg='#e6a817',
                                     font=('Consolas', 11, 'bold'))
        self.result_label.pack(pady=(5, 0))

        # ── Manual result buttons ──
        res_row = tk.Frame(self, bg=BG)
        res_row.pack(fill='x', padx=16, pady=(6, 0))

        tk.Label(res_row, text='Result:', bg=BG, fg='#aabbcc',
                 font=('Consolas', 10)).pack(side='left', padx=(0, 6))

        tk.Button(res_row, text='  BANKER  ',
                  bg='#3a1a22', fg=RED, relief='flat', bd=0,
                  font=('Consolas', 11, 'bold'),
                  activebackground='#5a2a32', activeforeground='white',
                  cursor='hand2', pady=5,
                  command=lambda: self._record_result('B')).pack(side='left', padx=3)

        tk.Button(res_row, text='  PLAYER  ',
                  bg='#1a1a3a', fg=BLUE, relief='flat', bd=0,
                  font=('Consolas', 11, 'bold'),
                  activebackground='#2a2a5a', activeforeground='white',
                  cursor='hand2', pady=5,
                  command=lambda: self._record_result('P')).pack(side='left', padx=3)

        tk.Button(res_row, text=' TIE ',
                  bg='#1a2a1a', fg='#44aa44', relief='flat', bd=0,
                  font=('Consolas', 11, 'bold'),
                  activebackground='#2a3a2a', activeforeground='white',
                  cursor='hand2', pady=5,
                  command=lambda: self._record_result('T')).pack(side='left', padx=3)

        # ── Stats + accuracy ──
        self.stats_label = tk.Label(self, text='',
                                    bg=BG, fg='#99bbcc',
                                    font=('Consolas', 10))
        self.stats_label.pack(pady=(6, 0))

        self.acc_label = tk.Label(self, text='Accuracy (last 20): ---',
                                  bg=BG, fg='#99ccaa',
                                  font=('Consolas', 10))
        self.acc_label.pack(pady=(2, 0))

        self.strat_label = tk.Label(self, text='',
                                    bg=BG, fg='#8899aa',
                                    font=('Consolas', 9))
        self.strat_label.pack(pady=(1, 0))

        # ── WAVE / STREAK PANEL ────────────────────────────────────────────────
        sep = tk.Frame(self, bg='#2a2a4a', height=1)
        sep.pack(fill='x', padx=10, pady=(8, 0))

        self.wave_frame = tk.Frame(self, bg=BG)
        self.wave_frame.pack(fill='x', padx=10, pady=(4, 6))

        # Mode banner (WAVE / CHOP / NEUTRAL)
        self.mode_canvas = tk.Canvas(self.wave_frame, bg=BG,
                                     height=36, highlightthickness=0)
        self.mode_canvas.pack(fill='x')

        # Streak detail row
        streak_row = tk.Frame(self.wave_frame, bg=BG)
        streak_row.pack(fill='x', pady=(2, 0))

        self.streak_label = tk.Label(streak_row, text='',
                                     bg=BG, fg='#aaaaaa',
                                     font=('Consolas', 13, 'bold'))
        self.streak_label.pack(side='left', padx=(4, 12))

        self.wave_tip_label = tk.Label(streak_row, text='',
                                       bg=BG, fg='#888888',
                                       font=('Consolas', 9),
                                       wraplength=280, justify='left')
        self.wave_tip_label.pack(side='left')

        # Mini road canvas — last 12 results as colored tiles
        self.mini_road_canvas = tk.Canvas(self.wave_frame, bg='#111122',
                                          height=24, highlightthickness=1,
                                          highlightbackground='#2a2a4a')
        self.mini_road_canvas.pack(fill='x', pady=(4, 2))

        # ── Bottom row ──
        tk.Button(self, text='Re-select Bead Plate Region',
                  bg='#e6a817', fg='#1a1a2e', relief='flat', bd=0,
                  font=('Consolas', 11, 'bold'),
                  activebackground='#ffcc44', activeforeground='#1a1a2e',
                  cursor='hand2', pady=10,
                  command=self._reselect).pack(side='bottom', fill='x')

    # ── drag ───────────────────────────────────────────────────────────────────
    def _drag_start(self, e):
        self._drag_data = {'x': e.x_root, 'y': e.y_root}

    def _drag_motion(self, e):
        dx = e.x_root - self._drag_data['x']
        dy = e.y_root - self._drag_data['y']
        self._drag_data.update({'x': e.x_root, 'y': e.y_root})
        self.geometry(f'+{self.winfo_x() + dx}+{self.winfo_y() + dy}')

    def _drag_end(self, e):
        self.cfg['overlay_geometry'] = self.geometry()
        save_config(self.cfg)

    # ── wave panel ─────────────────────────────────────────────────────────────
    def _update_wave_panel(self, streak_info, history):
        mode       = streak_info['mode']
        streak_val = streak_info['streak_val']
        streak_len = streak_info['streak_len']

        # Stop any running pulse
        if self._pulse_job:
            self.after_cancel(self._pulse_job)
            self._pulse_job = None

        if mode == 'wave':
            self._draw_mode_banner('RIDE THE WAVE', GOLD, '#1a1200')
            val_name = 'BANKER' if streak_val == 'B' else 'PLAYER'
            val_color = RED if streak_val == 'B' else BLUE
            self.streak_label.config(
                text=f'Streak  x{streak_len}  {val_name}',
                fg=val_color, bg=BG)
            tip = ('Keep betting ' + val_name +
                   ' — streak is active. Watch for chop signal.')
            self.wave_tip_label.config(text=tip, fg='#aabb88', bg=BG)
            self.wave_frame.config(bg=BG)
            self._start_wave_pulse(val_color)

        elif mode == 'chop':
            chop_pct = int(streak_info['chop_ratio'] * 100)
            self._draw_mode_banner(f'CHOP MODE  ({chop_pct}%)', '#66aaff', '#000a1a')
            self.streak_label.config(text='Alternating pattern',
                                     fg='#6688cc', bg=BG)
            self.wave_tip_label.config(
                text='Bet OPPOSITE of last result each hand.',
                fg='#8899bb', bg=BG)
            self.wave_frame.config(bg=BG)

        else:
            self._draw_mode_banner('NEUTRAL', '#555577', BG)
            slen_txt = (f'Last: {streak_val}  x{streak_len}'
                        if streak_val else '')
            self.streak_label.config(text=slen_txt, fg='#666688', bg=BG)
            self.wave_tip_label.config(text='No strong pattern detected.',
                                       fg='#555566', bg=BG)
            self.wave_frame.config(bg=BG)

        # Draw mini road (last 12 non-tie results)
        self._draw_mini_road(history)

    def _draw_mode_banner(self, text, fg_color, bg_color):
        self.mode_canvas.delete('all')
        self.mode_canvas.update_idletasks()
        w = self.mode_canvas.winfo_width() or 460
        self.mode_canvas.config(bg=bg_color)
        # Glow
        for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
            self.mode_canvas.create_text(
                w//2+dx, 18+dy, text=text,
                font=('Consolas', 13, 'bold'), fill='#000000')
        self.mode_canvas.create_text(
            w//2, 18, text=text,
            font=('Consolas', 13, 'bold'), fill=fg_color)

    def _start_wave_pulse(self, color):
        """Subtle background pulse when in wave mode."""
        phases = [BG, '#1a1a10', '#1a1800', '#1a1a10', BG]
        self._pulse_phase = 0

        def _pulse():
            if self._pulse_phase >= len(phases):
                self._pulse_phase = 0
            bg = phases[self._pulse_phase]
            self.mode_canvas.config(bg=bg)
            self._pulse_phase += 1
            self._pulse_job = self.after(400, _pulse)

        _pulse()

    def _draw_mini_road(self, history):
        """Draw last 14 non-tie results as small colored tiles."""
        self.mini_road_canvas.delete('all')
        self.mini_road_canvas.update_idletasks()
        cw = self.mini_road_canvas.winfo_width() or 460

        no_tie = [x for x in history if x != 'T']
        recent = no_tie[-14:]
        if not recent:
            return

        tile_w  = max(18, cw // 14)
        tile_h  = 18
        pad_y   = 3
        total_w = len(recent) * tile_w
        start_x = max(4, (cw - total_w) // 2)

        for i, r in enumerate(recent):
            x0 = start_x + i * tile_w + 1
            x1 = x0 + tile_w - 3
            y0 = pad_y
            y1 = pad_y + tile_h

            fill = RED if r == 'B' else BLUE
            # Highlight the most recent
            outline = '#ffffff' if i == len(recent) - 1 else fill
            radius  = 3
            self.mini_road_canvas.create_oval(x0+1, y0+1, x1-1, y1-1,
                                              fill=fill, outline=outline,
                                              width=1 if i < len(recent)-1 else 2)

    # ── result recording ───────────────────────────────────────────────────────
    def _record_result(self, actual_key):
        if actual_key == 'T':
            self._last_result_text  = 'Tie — no score'
            self._last_result_color = '#44aa44'
            self.result_label.config(text=self._last_result_text,
                                     fg=self._last_result_color)
            self._result_recorded = False
            return

        if self._last_pred_key is None or self._result_recorded:
            return

        correct, acc_str = record_outcome(
            self._last_pred_key, actual_key, self._last_active_strats)
        self._result_recorded = True

        if correct:
            self._last_result_text  = f'CORRECT  (was {actual_key})'
            self._last_result_color = GREEN
        else:
            self._last_result_text  = f'WRONG  (was {actual_key})'
            self._last_result_color = RED

        self.result_label.config(text=self._last_result_text,
                                 fg=self._last_result_color)
        self.acc_label.config(text=f'Accuracy (last 20): {acc_str}', fg=GREEN)

        strat_str = get_strategy_stats()
        if strat_str:
            self.strat_label.config(text=strat_str)

    def _reselect(self):
        self.withdraw()
        self.cfg = setup_wizard(self.cfg, parent=self)
        self.deiconify()

    def quit_app(self):
        save_config(self.cfg)
        self.destroy()

    # ── display helpers ────────────────────────────────────────────────────────
    def _draw_bar(self, conf, color):
        self.bar_canvas.delete('all')
        self.bar_canvas.update_idletasks()
        bw = self.bar_canvas.winfo_width()
        if bw < 2:
            bw = 280
        fw = int(bw * conf / 100)
        self.bar_canvas.create_rectangle(0, 0, fw, 30, fill=color, outline='')
        self.bar_canvas.create_text(bw // 2, 15,
                                    text=f'{conf:.1f}%',
                                    fill='white',
                                    font=('Consolas', 12, 'bold'))

    def _set_error(self, msg):
        self.pred_label.config(text='OFFLINE', fg='#555555')
        self.conf_label.config(text=msg[:40])
        self.reason_label.config(text='')
        self.result_label.config(text='')
        self.stats_label.config(text='')
        self.acc_label.config(text='Accuracy: ---')
        self.bar_canvas.delete('all')

    # ── main refresh ───────────────────────────────────────────────────────────
    def refresh_loop(self):
        try:
            region  = tuple(self.cfg['bead_region'])
            img     = capture_region(region)
            history = read_bead_plate(img, self.cfg['grid_cols'])

            pred_label, conf, reason, pred_key, active_strats = predict(history)

            if pred_key != self._last_pred_key:
                self._last_pred_key      = pred_key
                self._last_active_strats = active_strats
                self._result_recorded    = False
                self.result_label.config(text='-- awaiting result --',
                                         fg='#e6a817')

            stats   = get_stats(history)
            acc_str = get_accuracy_str()

            color = RED if pred_label == 'BANKER' else BLUE
            self.pred_label.config(text=pred_label, fg=color)
            self._draw_bar(conf, color)
            self.conf_label.config(text='confidence')
            self.reason_label.config(text=reason)

            last5 = ' '.join(f'[{r}]' for r in stats['last_5'])
            self.stats_label.config(
                text=f"B:{stats['B']}  P:{stats['P']}  T:{stats['T']}    {last5}"
            )
            self.acc_label.config(
                text=f'Accuracy (last 20): {acc_str}',
                fg=GREEN if acc_str != '---' else '#445566'
            )

            strat_str = get_strategy_stats()
            self.strat_label.config(text=strat_str if strat_str else '')

            # Update wave/streak panel
            streak_info = get_streak_info(history)
            self._update_wave_panel(streak_info, history)

        except Exception as ex:
            self._set_error(str(ex))

        self.after(self.cfg['refresh_ms'], self.refresh_loop)


# ── entry point ────────────────────────────────────────────────────────────────
def main():
    cfg = load_config()

    if cfg['bead_region'] is None:
        info = tk.Tk()
        info.withdraw()
        messagebox.showinfo(
            'Baccarat Monitor - First Run',
            'On the next screen, drag a rectangle over the BEAD PLATE\n'
            '(the coloured dot grid on the left side of the game).\n\n'
            'Banker = red dots    Player = blue dots'
        )
        info.destroy()
        cfg = setup_wizard(cfg)

    if cfg['bead_region'] is None:
        return

    app = BaccaratMonitor(cfg)
    app.refresh_loop()
    app.mainloop()


if __name__ == '__main__':
    main()
