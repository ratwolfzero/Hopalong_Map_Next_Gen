"""Gumowski–Mira attractor explorer (PySide6).

    pip install PySide6 numpy        # numba is optional but makes it much faster
    python gumowski_mira_qt.py
"""
import colorsys
import math
import sys

import numpy as np
from PySide6.QtCore import QElapsedTimer, Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QHBoxLayout,
                               QLabel, QPushButton, QSlider, QVBoxLayout, QWidget)

try:
    from numba import njit
    FAST = True
except ImportError:                      # pure-Python fallback, fewer points
    njit = lambda f: f
    FAST = False

WARM = 2000
MAXN = 100_000 if FAST else 30_000      # points drawn in the reveal animation
SWN = 30_000 if FAST else 8_000         # points per frame while sweeping

# key: (min, max, step, decimals, label)
R = {'a':  (0.0, 0.02, 0.0001, 4, 'a'),
     'b':  (0.01, 0.2, 0.001, 3, 'b'),
     'mu': (-1.0, 1.0, 0.001, 3, 'μ'),
     'x0': (-10.0, 10.0, 0.1, 1, 'x₀'),
     'y0': (-10.0, 10.0, 0.1, 1, 'y₀')}

PRESETS = {
    'Original (a 0.009, μ −0.801)': dict(a=.009, b=.05, mu=-.801, x0=1, y0=1),
    'a 0.008, μ −0.496':            dict(a=.008, b=.05, mu=-.496, x0=1, y0=1),
    'a 0.008, μ −0.7':              dict(a=.008, b=.05, mu=-.7,   x0=1, y0=1),
}

LUT = np.array([[int(255 * c) for c in colorsys.hls_to_rgb(h / 360, .52, .85)]
                for h in range(0, 360, 6)], np.uint8)


@njit
def orbit(a, b, mu, x0, y0, n, warm, out):
    """Fill out[:n] with the orbit after `warm` skipped steps; return 0 if it escapes."""
    x = x0
    y = y0
    for i in range(warm + n):
        xn = y + a * (1 - b * y * y) * y + mu * x + 2 * (1 - mu) * x * x / (1 + x * x)
        y = -x + mu * xn + 2 * (1 - mu) * xn * xn / (1 + xn * xn)
        x = xn
        if not (abs(x) < 1e3 and abs(y) < 1e3):
            return 0
        if i >= warm:
            out[i - warm, 0] = x
            out[i - warm, 1] = y
    return n


class Canvas(QWidget):
    """Draws points straight into a numpy-backed image, so big orbits stay fast."""

    def __init__(self, params):
        super().__init__()
        self.setMinimumSize(420, 420)
        self.P = params                  # shared with the window
        self.nreq = MAXN
        self.pts = np.zeros((MAXN, 2))
        self.n = self.shown = 0
        self.size, self.colour, self.dark = 1.2, False, False
        self.sc = self.ox = self.oy = 0.0
        self.cols = None
        self.buf = self.img = None
        self.dpr = 1.0

    def resizeEvent(self, e):
        self.dpr = self.devicePixelRatioF()
        w, h = max(1, int(self.width() * self.dpr)), max(1, int(self.height() * self.dpr))
        self.buf = np.zeros((h, w, 4), np.uint8)
        self.buf[..., 3] = 255
        self.img = QImage(self.buf.data, w, h, w * 4, QImage.Format.Format_RGBX8888)
        self.img.setDevicePixelRatio(self.dpr)
        self.restart()

    def paintEvent(self, e):
        if self.img is not None:
            QPainter(self).drawImage(0, 0, self.img)

    def restart(self, n=None):
        if self.buf is None:
            return
        self.nreq = n or self.nreq
        P = self.P
        self.n = int(orbit(P['a'], P['b'], P['mu'], P['x0'], P['y0'], self.nreq, WARM, self.pts))
        self.shown = 0
        self.buf[..., :3] = (8, 9, 11) if self.dark else (255, 255, 255)
        if self.n:
            xs, ys = self.pts[:self.n, 0], self.pts[:self.n, 1]
            h, w = self.buf.shape[:2]
            sx, sy = max(xs.max() - xs.min(), 1e-3), max(ys.max() - ys.min(), 1e-3)
            self.sc = min(w * .94 / sx, h * .94 / sy)
            self.ox = w / 2 - (xs.max() + xs.min()) / 2 * self.sc
            self.oy = h / 2 + (ys.max() + ys.min()) / 2 * self.sc
            if self.colour:
                self.cols = LUT[(np.arange(self.n) / self.n * 60).astype(int)]
        self.update()

    def reveal(self, count):
        if self.n and self.shown < self.n:
            end = min(self.n, self.shown + int(count))
            self.draw_chunk(self.shown, end)
            self.shown = end
            self.update()

    def draw_chunk(self, i0, i1):
        h, w = self.buf.shape[:2]
        d = max(1, int(round(self.size * self.dpr)))
        lo = -(d // 2)
        px = (self.pts[i0:i1, 0] * self.sc + self.ox).astype(np.int32)
        py = (self.oy - self.pts[i0:i1, 1] * self.sc).astype(np.int32)
        col = self.cols[i0:i1] if self.colour else \
            np.array((242, 242, 242) if self.dark else (0, 0, 0), np.uint8)
        for dy in range(lo, lo + d):
            for dx in range(lo, lo + d):
                qx, qy = px + dx, py + dy
                m = (qx >= 0) & (qx < w) & (qy >= 0) & (qy < h)
                self.buf[qy[m], qx[m], :3] = col[m] if self.colour else col


class FSlider(QWidget):
    """Float slider with a name on the left and the value on the right."""
    changed = Signal(float)

    def __init__(self, label, lo, hi, step, dec, value):
        super().__init__()
        self.lo, self.step, self.dec = lo, step, dec
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        name = QLabel(label)
        name.setFixedWidth(40)
        self.s = QSlider(Qt.Orientation.Horizontal)
        self.s.setRange(0, round((hi - lo) / step))
        self.val = QLabel()
        self.val.setFixedWidth(64)
        self.val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        for wdg, st in ((name, 0), (self.s, 1), (self.val, 0)):
            lay.addWidget(wdg, st)
        self.s.valueChanged.connect(self._moved)
        self.set(value)

    def value(self):
        return self.lo + self.s.value() * self.step

    def set(self, v):                    # programmatic update, no signal
        self.s.blockSignals(True)
        self.s.setValue(round((v - self.lo) / self.step))
        self.s.blockSignals(False)
        self.val.setText(f'{v:.{self.dec}f}')

    def _moved(self, _):
        v = self.value()
        self.val.setText(f'{v:.{self.dec}f}')
        self.changed.emit(v)


class Win(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Gumowski–Mira attractor')
        self.P = dict(next(iter(PRESETS.values())))
        self.sweeping, self.t, self.last = False, 0.0, 0.0
        self.canvas = Canvas(self.P)

        side = QVBoxLayout()
        self.pre = QComboBox()
        self.pre.addItems(PRESETS)
        self.pre.currentTextChanged.connect(self.load_preset)
        side.addWidget(self.pre)

        self.sl = {}
        for k, (lo, hi, st, dec, lab) in R.items():
            self.sl[k] = FSlider(lab, lo, hi, st, dec, self.P[k])
            self.sl[k].changed.connect(lambda v, k=k: self.param(k, v))
            side.addWidget(self.sl[k])

        row = QHBoxLayout()
        self.key = QComboBox()
        for k, spec in R.items():
            self.key.addItem(f'sweep {spec[4]}', k)
        self.key.setCurrentIndex(list(R).index('mu'))
        self.key.currentIndexChanged.connect(lambda _: self.sweeping and self.set_t())
        self.sw = QPushButton('Sweep')
        self.sw.setCheckable(True)
        self.sw.toggled.connect(self.toggle_sweep)
        row.addWidget(self.key, 1)
        row.addWidget(self.sw)
        side.addLayout(row)

        self.speed = FSlider('speed', 0.1, 1.5, 0.05, 2, 0.4)
        self.dots = FSlider('dots', 0.5, 4.0, 0.1, 1, 1.2)
        self.per = FSlider('draw', 500, 20000, 500, 0, 3000)
        self.dots.changed.connect(self.set_dots)
        for w in (self.speed, self.dots, self.per):
            side.addWidget(w)

        self.col = QCheckBox('Colour by time along the orbit')
        self.drk = QCheckBox('Dark canvas')
        self.col.toggled.connect(lambda on: self.flag('colour', on))
        self.drk.toggled.connect(lambda on: self.flag('dark', on))
        rp = QPushButton('Replay')
        rp.clicked.connect(self.restart)
        self.status = QLabel()
        self.status.setWordWrap(True)
        for w in (self.col, self.drk, rp, self.status):
            side.addWidget(w)
        side.addStretch(1)

        panel = QWidget()
        panel.setFixedWidth(330)
        panel.setLayout(side)
        root = QHBoxLayout(self)
        root.addWidget(self.canvas, 1)
        root.addWidget(panel)

        self.clock = QElapsedTimer()
        self.clock.start()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(16)

    # --- state changes ---
    def sweep_key(self):
        return self.key.currentData()

    def restart(self):
        self.canvas.restart(SWN if self.sweeping else MAXN)
        if self.sweeping:
            self.canvas.reveal(SWN)

    def param(self, k, v):
        self.P[k] = v
        if not self.sweeping:
            self.restart()
        elif k == self.sweep_key():
            self.set_t()

    def load_preset(self, name):
        self.P.update(PRESETS[name])
        for k, s in self.sl.items():
            s.set(self.P[k])
        if self.sweeping:
            self.set_t()
        else:
            self.restart()

    def set_dots(self, v):
        self.canvas.size = v
        self.restart()

    def flag(self, name, on):
        setattr(self.canvas, name, on)
        self.restart()

    def set_t(self):                     # start the sweep from the current value
        lo, hi = R[self.sweep_key()][:2]
        f = min(1.0, max(0.0, (self.P[self.sweep_key()] - lo) / (hi - lo)))
        self.t = math.acos(1 - 2 * f)

    def toggle_sweep(self, on):
        self.sweeping = on
        self.sw.setText('Stop' if on else 'Sweep')
        if on:
            self.set_t()
        self.restart()

    # --- animation ---
    def tick(self):
        now = self.clock.elapsed() / 1000
        dt, self.last = min(now - self.last, 0.1), now
        if self.sweeping:
            self.t += dt * self.speed.value()
            k = self.sweep_key()
            lo, hi = R[k][:2]
            self.P[k] = lo + (hi - lo) * (0.5 - 0.5 * math.cos(self.t))
            self.sl[k].set(self.P[k])
            self.restart()
        else:
            self.canvas.reveal(self.per.value())
        c = self.canvas
        self.status.setText('The orbit escapes to infinity for these values. Nudge a or μ.'
                            if c.n == 0 else f'{c.shown:,} points'
                            + ('' if FAST else '   (install numba for more points and a smoother sweep)'))


if __name__ == '__main__':
    app = QApplication(sys.argv)
    win = Win()
    win.resize(1100, 720)
    win.show()
    sys.exit(app.exec())
