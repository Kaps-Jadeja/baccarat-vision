import json
import os
import tkinter as tk
from tkinter import messagebox

from capture import list_monitors, capture_region, read_bead_plate
from predictor import predict, get_stats, record_outcome, get_accuracy_str

CONFIG_FILE = os.path.join(os.path.dirname(__file__), 'config.json')

DEFAULTS = {
    'monitor_index':    2,
    'bead_region':      None,
    'grid_cols':        18,
    'refresh_ms':       1500,
    'overlay_geometry': '500x450+10+100'
}

BG     = '#1a1a2e'
FG     = '#e0e0e0'
RED    = '#e94560'
BLUE   = '#5b9bd5'
GREEN  = '#44cc77'
ACCENT = '#16213e'
BTN_FG = '#aaaaaa'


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
    """
    parent: pass the running BaccaratMonitor tk.Tk instance when calling
            from inside the app, so we use Toplevel instead of a new Tk root.
    """
    result = {}

    mon_w = monitor['width']
    mon_h = monitor['height']
    mon_x = monitor['left']
    mon_y = monitor['top']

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

    idx = cfg.get('monitor_index', 2) - 1
    idx = max(0, min(idx, len(monitors) - 1))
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

        # State tracking for learning
        self._last_pred_key     = None  # 'B' or 'P' — current prediction
        self._last_result_text  = ''    # displayed feedback string
        self._last_result_color = FG
        self._result_recorded   = False # prevent double-recording per hand

        self.overrideredirect(True)
        self.attributes('-topmost', True)
        self.attributes('-alpha', 0.92)
        self.configure(bg=BG)

        # Centre on primary screen on first run, else use saved position
        geo = cfg.get('overlay_geometry', '')
        if '+' not in geo:
            self.geometry('500x450+10+100')
        else:
            pos = '+' + geo.split('+', 1)[1]
            self.geometry(f'500x450{pos}')

        self.lift()
        self.focus_force()
        self.update()

        self._build_ui()
        self._drag_data = {}

    def _build_ui(self):
        # Title / drag bar
        title_bar = tk.Frame(self, bg='#050510', height=52, cursor='fleur')
        title_bar.pack(fill='x')
        title_bar.pack_propagate(False)

        # Neon glow title using Canvas layered text
        title_canvas = tk.Canvas(title_bar, bg='#050510',
                                 height=52, highlightthickness=0,
                                 cursor='fleur')
        title_canvas.pack(side='left', fill='both', expand=True)

        def _draw_neon_title(event=None):
            title_canvas.delete('all')
            cx = title_canvas.winfo_width() // 2
            cy = 28
            txt = 'BACCARAT MONITOR'
            font = ('Consolas', 16, 'bold')
            # Outer glow layers (dark green, wide spread)
            for offset in [4, 3]:
                for dx in [-offset, 0, offset]:
                    for dy in [-offset, 0, offset]:
                        title_canvas.create_text(cx+dx, cy+dy, text=txt,
                            font=font, fill='#003300')
            # Mid glow layers
            for offset in [2]:
                for dx in [-offset, 0, offset]:
                    for dy in [-offset, 0, offset]:
                        title_canvas.create_text(cx+dx, cy+dy, text=txt,
                            font=font, fill='#007700')
            # Inner glow
            for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
                title_canvas.create_text(cx+dx, cy+dy, text=txt,
                    font=font, fill='#00cc44')
            # Core neon text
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

        # Prediction
        self.pred_label = tk.Label(self, text='WAITING',
                                   bg=BG, fg='#444466',
                                   font=('Consolas', 48, 'bold'))
        self.pred_label.pack(pady=(10, 2))

        # Confidence bar
        bar_frame = tk.Frame(self, bg=BG)
        bar_frame.pack(fill='x', padx=20)
        self.bar_canvas = tk.Canvas(bar_frame, bg='#0d0d1a',
                                    height=30, highlightthickness=0)
        self.bar_canvas.pack(fill='x')

        self.conf_label = tk.Label(self, text='',
                                   bg=BG, fg='#bbbbbb',
                                   font=('Consolas', 10))
        self.conf_label.pack()

        # Reason
        self.reason_label = tk.Label(self, text='',
                                     bg=BG, fg='#aaaadd',
                                     font=('Consolas', 10),
                                     wraplength=380)
        self.reason_label.pack(pady=(3, 0))

        # Last result feedback
        self.result_label = tk.Label(self, text='-- awaiting result --',
                                     bg=BG, fg='#e6a817',
                                     font=('Consolas', 11, 'bold'))
        self.result_label.pack(pady=(5, 0))

        # Manual result buttons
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

        # Stats + accuracy
        self.stats_label = tk.Label(self, text='',
                                    bg=BG, fg='#99bbcc',
                                    font=('Consolas', 10))
        self.stats_label.pack(pady=(6, 0))

        self.acc_label = tk.Label(self, text='Accuracy (last 20): ---',
                                  bg=BG, fg='#99ccaa',
                                  font=('Consolas', 10))
        self.acc_label.pack(pady=(2, 0))

        # Bottom row — full-width vibrant Re-select button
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

    def _record_result(self, actual_key):
        """Called when user presses BANKER / PLAYER / TIE after a hand."""
        if actual_key == 'T':
            # Tie — don't score prediction, just acknowledge
            self._last_result_text  = 'Tie — no score'
            self._last_result_color = '#44aa44'
            self.result_label.config(text=self._last_result_text,
                                     fg=self._last_result_color)
            # Reset so next prediction starts fresh
            self._result_recorded = False
            return

        if self._last_pred_key is None or self._result_recorded:
            return

        correct, acc_str = record_outcome(self._last_pred_key, actual_key)
        self._result_recorded = True

        if correct:
            self._last_result_text  = f'CORRECT  (was {actual_key})'
            self._last_result_color = GREEN
        else:
            self._last_result_text  = f'WRONG  (was {actual_key})'
            self._last_result_color = RED

        self.result_label.config(text=self._last_result_text,
                                 fg=self._last_result_color)
        self.acc_label.config(text=f'Accuracy (last 20): {acc_str}',
                              fg=GREEN)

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
        pass  # status dot removed
        self.bar_canvas.delete('all')

    # ── main refresh ───────────────────────────────────────────────────────────
    def refresh_loop(self):
        try:
            region  = tuple(self.cfg['bead_region'])
            img     = capture_region(region)
            history = read_bead_plate(img, self.cfg['grid_cols'])

            # Make prediction
            pred_label, conf, reason, pred_key = predict(history)

            # Only reset result_recorded when the prediction changes
            if pred_key != self._last_pred_key:
                self._last_pred_key   = pred_key
                self._result_recorded = False
                self.result_label.config(text='-- awaiting result --',
                                         fg='#e6a817')

            stats   = get_stats(history)
            acc_str = get_accuracy_str()

            # Update display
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
