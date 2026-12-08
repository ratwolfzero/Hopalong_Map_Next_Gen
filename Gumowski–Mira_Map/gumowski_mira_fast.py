import os
import sys
import time
import resource
import warnings

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from numba import njit, prange, get_num_threads

# ----------------------------------------------------------------------------------------------
# Gumowski-Mira map (I. Gumowski and C. Mira; see README_DELTA.md for the history)
#
#   f(x)   = c*x + 2*(1 - c) * x^2 / (1 + x^2)
#   x_next = y + a*(1 - b*y^2)*y + f(x)
#   y_next = -x + f(x_next)
#
# a = alpha, b = beta, c = mu (notation of the original papers).  For a = 0 the map is exactly
# area-preserving (Jacobian determinant 1); for a > 0 it is "quasi-conservative". The picture is
# the orbit of ONE start point (x0, y0), not a property of a, b, c alone.
# (0, 0) and (1, 0) are fixed points for every a, b, c, so the orbit must not start there.
#
# Only + - * / are used (no sin/cos/exp), so both passes reproduce the orbit bit for bit.
# Do NOT switch on numba's fastmath.
# ----------------------------------------------------------------------------------------------

# ----------------------------------------------------------------------------------------------
# Tuning constants
# ----------------------------------------------------------------------------------------------

# Independent orbit segments advanced in lock-step inside one task. The map is a serial
# dependency chain (division latency), so interleaving several segments lets the CPU overlap
# them. NOTE: the kernel below is written out for exactly 4 lanes (explicit scalar variables).
LANES = 4

# Below this many points the parallel machinery isn't worth its set-up cost.
PARALLEL_THRESHOLD = 1_000_000

# Upper bound on the points plotted by one task, so its uint32 pixel counters cannot overflow.
# The per-task histograms are summed into uint64 afterwards, so n itself is not limited.
MAX_POINTS_PER_TASK = 1 << 31

# Where the PNG files are written.
OUTPUT_DIR = '/Users/ralf/Projects/hopalong_pictures'

# How a pixel's hit count is mapped onto the colour map.
SCALES = ('linear', 'sqrt', 'log')

# 'counts': hits per pixel (original image). 'density': equal-width bins + colour bar in
# probability-density units (same numbers as np.histogram2d(..., density=True)).
OUTPUTS = ('counts', 'density')

# Default map parameters and start point (a nice, bounded orbit).
DEFAULT_PARAMS = (0.008, 0.05, -0.496)
DEFAULT_START = (0.0, 0.5)


# ----------------------------------------------------------------------------------------------
# User input
# ----------------------------------------------------------------------------------------------

def validate_input(prompt, input_type=float, check_positive_non_zero=False, min_value=None,
                   default=None):
    # Prompt for and return user input validated by type and specific checks.
    # An empty answer returns `default` (if one is given).
    while True:
        try:
            raw = input(prompt).strip()
            if raw == '' and default is not None:
                return default
            value = float(raw)
            if input_type == int:
                if not value.is_integer():
                    raise ValueError('Please enter an integer.')
                value = int(value)
            if check_positive_non_zero and value <= 0:
                raise ValueError('The value must be positive and non-zero.')
            if min_value is not None and value < min_value:
                raise ValueError(f'The value must be at least {min_value}.')
            return value
        except ValueError as e:
            print(
                f'Invalid input. Please enter a valid {input_type.__name__} value. ({e})')


def validate_start_point(x0, y0):
    # (0, 0) and (1, 0) are fixed points of the map for all a, b, c: the orbit would never move.
    while (x0, y0) in ((0, 0), (1, 0)):
        print(f'Invalid start point: ({x0:g}, {y0:g}) is a fixed point of the map.')
        x0 = validate_input('Enter a float value for the start "x0": ')
        y0 = validate_input('Enter a float value for the start "y0": ')
    return x0, y0


def validate_choice(prompt, options, default):
    while True:
        value = input(prompt).strip().lower() or default
        if value in options:
            return value
        print(f'Invalid input. Please enter one of: {", ".join(options)}.')


def get_attractor_parameters():
    da, db, dc = DEFAULT_PARAMS
    dx0, dy0 = DEFAULT_START
    a = validate_input(f'Enter a float value for "a" (alpha) [{da}]: ', default=da)
    b = validate_input(f'Enter a float value for "b" (beta) [{db}]: ', default=db)
    c = validate_input(f'Enter a float value for "c" (mu) [{dc}]: ', default=dc)
    x0 = validate_input(f'Enter a float value for the start "x0" [{dx0}]: ', default=dx0)
    y0 = validate_input(f'Enter a float value for the start "y0" [{dy0}]: ', default=dy0)
    x0, y0 = validate_start_point(x0, y0)
    n = validate_input(
        'Enter a positive integer value > 1000 for "n": ', int, True, 1000)
    scale = validate_choice(
        'Colour scale (linear / sqrt / log) [linear]: ', SCALES, 'linear')
    output = validate_choice(
        'Colour bar shows (counts / density) [counts]: ', OUTPUTS, 'counts')
    return {'a': a, 'b': b, 'c': c, 'x0': x0, 'y0': y0, 'n': n,
            'scale': scale, 'output': output}


# ----------------------------------------------------------------------------------------------
# Orbit plan: the n points are cut into `segments` consecutive pieces of `seg` points each
# (the last piece also takes the `rem` leftover points). Pass 1 walks the orbit once, serially,
# and records the bounds plus the state at the start of every piece (and the final state after
# the last point). Pass 2 can then replay the pieces independently - and in parallel - and
# visits exactly the same points as one sequential run would. At the end of every piece pass 2
# compares its state with the next checkpoint, which proves that the replay was exact.
# ----------------------------------------------------------------------------------------------

def make_plan(n):
    if n >= PARALLEL_THRESHOLD:
        # 2x threads, ceil-div
        tasks = max(2 * get_num_threads(), -(-n // MAX_POINTS_PER_TASK))
    else:
        tasks = 1
    segments = tasks * LANES
    return tasks, segments, n // segments, n % segments


@njit(inline='always')
def _step(x, y, a, b, c):
    # One Gumowski-Mira iteration. Only + - * / are used, which IEEE 754 specifies exactly,
    # so the orbit is reproducible bit for bit. The same function is used in both passes.
    k = 2.0 * (1.0 - c)
    x2 = x * x
    fx = c * x + k * x2 / (1.0 + x2)
    xn = y + a * (1.0 - b * y * y) * y + fx
    xn2 = xn * xn
    fxn = c * xn + k * xn2 / (1.0 + xn2)
    return xn, fxn - x


@njit(inline='always')
def _same(u, v):
    # Exact equality; NaN counts as equal to NaN (a diverged orbit is reported elsewhere).
    return u == v or (u != u and v != v)


@njit(cache=True)
def first_pass(a, b, c, x0, y0, segments, seg, rem):
    # Pass 1: extents of the orbit plus the start state of every segment (a tiny array).
    # The last row of `checkpoints` is the state after the final point (used for the check).
    checkpoints = np.empty((segments + 1, 2))
    x = x0
    y = y0
    # (x0, y0) is the first orbit point, so it is a valid starting value
    min_x = max_x = x0
    min_y = max_y = y0

    for k in range(segments):
        checkpoints[k, 0] = x
        checkpoints[k, 1] = y
        count = seg + rem if k == segments - 1 else seg
        for _ in range(count):
            if x < min_x:
                min_x = x
            if x > max_x:
                max_x = x
            if y < min_y:
                min_y = y
            if y > max_y:
                max_y = y
            x, y = _step(x, y, a, b, c)

    checkpoints[segments, 0] = x
    checkpoints[segments, 1] = y
    return (min_x, max_x, min_y, max_y), checkpoints


@njit(inline='always')
def _hit(x, y, min_x, min_y, scale_x, scale_y, hist, uniform):
    h, w = hist.shape
    fx = (x - min_x) * scale_x
    fy = (y - min_y) * scale_y
    if uniform:
        # Equal-width bins [edge_i, edge_i+1), exactly like np.histogram2d. Last bin is closed.
        px = np.floor(fx)
        py = np.floor(fy)
        if px == w:
            px = w - 1.0
        if py == h:
            py = h - 1.0
    else:
        # "Pixel" mode (the original image): np.rint rounds half-to-even like Python's round().
        px = np.rint(fx)
        py = np.rint(fy)
    # Range-check in float *before* the int cast, so NaN/inf points are discarded instead of
    # hitting a garbage index.
    if 0.0 <= px < w and 0.0 <= py < h:
        hist[int(py), int(px)] += 1


@njit(cache=True, parallel=True)
def second_pass(a, b, c, tasks, seg, rem, checkpoints, extents, image_size, uniform):
    # Pass 2: every task replays LANES consecutive segments in lock-step into its OWN uint32
    # histogram (no sharing -> no locks, no atomics, cache friendly).
    # Returns the histograms and, per task, a flag that is 1 if the replayed end state of any
    # lane differs from the checkpoint recorded by pass 1 (it must always be 0).
    h, w = image_size
    min_x, max_x, min_y, max_y = extents
    # pixel mode: first/last grid point sit ON min/max (w-1 steps); uniform mode: w equal bins
    scale_x = (w if uniform else w - 1) / (max_x - min_x)  # column
    scale_y = (h if uniform else h - 1) / (max_y - min_y)  # row

    hists = np.zeros((tasks, h, w), dtype=np.uint32)
    bad = np.zeros(tasks, dtype=np.uint8)

    for t in prange(tasks):
        hist = hists[t]
        k = t * LANES
        x0, y0 = checkpoints[k, 0], checkpoints[k, 1]
        x1, y1 = checkpoints[k + 1, 0], checkpoints[k + 1, 1]
        x2, y2 = checkpoints[k + 2, 0], checkpoints[k + 2, 1]
        x3, y3 = checkpoints[k + 3, 0], checkpoints[k + 3, 1]

        for _ in range(seg):
            # four independent dependency chains -> the CPU can overlap their latencies
            _hit(x0, y0, min_x, min_y, scale_x, scale_y, hist, uniform)
            _hit(x1, y1, min_x, min_y, scale_x, scale_y, hist, uniform)
            _hit(x2, y2, min_x, min_y, scale_x, scale_y, hist, uniform)
            _hit(x3, y3, min_x, min_y, scale_x, scale_y, hist, uniform)
            x0, y0 = _step(x0, y0, a, b, c)
            x1, y1 = _step(x1, y1, a, b, c)
            x2, y2 = _step(x2, y2, a, b, c)
            x3, y3 = _step(x3, y3, a, b, c)

        if t == tasks - 1:  # leftover points belong to the very last segment of the orbit
            for _ in range(rem):
                _hit(x3, y3, min_x, min_y, scale_x, scale_y, hist, uniform)
                x3, y3 = _step(x3, y3, a, b, c)

        # Lane j must now be exactly where pass 1 recorded the start of segment k + j + 1
        # (for the last lane of the last task: the final state of the whole orbit).
        ok = (_same(x0, checkpoints[k + 1, 0]) and _same(y0, checkpoints[k + 1, 1]) and
              _same(x1, checkpoints[k + 2, 0]) and _same(y1, checkpoints[k + 2, 1]) and
              _same(x2, checkpoints[k + 3, 0]) and _same(y2, checkpoints[k + 3, 1]) and
              _same(x3, checkpoints[k + 4, 0]) and _same(y3, checkpoints[k + 4, 1]))
        if not ok:
            bad[t] = 1

    return hists, bad


def check_orbit(extents, checkpoints):
    # Reject orbits for which a picture would be meaningless.
    min_x, max_x, min_y, max_y = extents
    if not (np.isfinite(extents).all() and np.isfinite(checkpoints[-1]).all()):
        raise ValueError('The orbit diverged (overflow / NaN). Try other parameters or a '
                         'different start point.')
    if max_x == min_x or max_y == min_y:
        raise ValueError('The orbit does not move (fixed point, or it collapses onto a line '
                         'parallel to an axis). Try another start point.')


def compute_trajectory_image(a, b, c, n, image_size, uniform_bins=False,
                             start=DEFAULT_START):
    # Returns (hit counts as uint64, extents, (pass1_seconds, pass2_seconds)).
    # uniform_bins=True -> equal-width histogram bins (needed for a true density).
    # start = (x0, y0) is the first point of the orbit.
    x0, y0 = float(start[0]), float(start[1])
    tasks, segments, seg, rem = make_plan(n)

    t0 = time.perf_counter()
    extents, checkpoints = first_pass(a, b, c, x0, y0, segments, seg, rem)
    t1 = time.perf_counter()
    check_orbit(extents, checkpoints)
    hists, bad = second_pass(a, b, c, tasks, seg, rem, checkpoints,
                             extents, image_size, uniform_bins)
    image = hists.sum(axis=0, dtype=np.uint64)
    t2 = time.perf_counter()

    if bad.any():
        warnings.warn(
            f'Pass 2 did not reproduce the orbit of pass 1 in {int(bad.sum())} of {tasks} '
            f'tasks: the image is NOT exact (check for fastmath or differing arithmetic).',
            RuntimeWarning)
    return image, extents, (t1 - t0, t2 - t1)


def density_factor(counts, extents):
    # Probability density = counts * factor = counts / (N * dx * dy). Only valid for the
    # uniform-bin mode. N is the number of points in the grid (== n, since the extents were
    # taken from the very same orbit). Integrating the result over the area gives exactly 1.
    min_x, max_x, min_y, max_y = extents
    h, w = counts.shape
    dx, dy = (max_x - min_x) / w, (max_y - min_y) / h
    return 1.0 / (int(counts.sum()) * dx * dy)


def warm_up():
    # Trigger JIT compilation (or loading from the on-disk cache) before timing anything.
    a, b, c = DEFAULT_PARAMS
    compute_trajectory_image(a, b, c, 1000, (2, 2), start=DEFAULT_START)


# ----------------------------------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------------------------------

def setup_plot(ax, title=None, xlabel=None, ylabel=None):
    if title:
        ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)


def make_norm(image, scale):
    #   relative brightness 0..1:
    #   linear: d/max      sqrt: sqrt(d/max)      log: ln(1+d)/ln(1+max)
    max_hit = max(int(np.max(image)), 1)
    if scale == 'sqrt':
        return mcolors.PowerNorm(gamma=0.5, vmin=0, vmax=max_hit)
    if scale == 'log':
        return mcolors.FuncNorm((np.log1p, np.expm1), vmin=0, vmax=max_hit)
    return mcolors.Normalize(vmin=0, vmax=max_hit)


def colorbar(fig, ax, img, norm, scale, factor=None):
    cbar = fig.colorbar(img, ax=ax, location='bottom')
    # Ticks evenly spaced on the *colour bar* (not in hit counts).
    ticks = norm.inverse(np.linspace(0.0, 1.0, 8))
    if factor is None:
        cbar.set_label(f'Pixel Density (scale: {scale}, 0 - max)')
        labels = np.rint(ticks).astype(np.int64)
        # drop duplicate labels (tiny max counts)
        _, keep = np.unique(labels, return_index=True)
        keep = np.sort(keep)
        ticks = ticks[keep]
        texts = [f'{int(v):,}' for v in labels[keep]]
    else:
        # Density = counts * factor: a pure unit change of the colour bar, nothing is re-binned.
        cbar.set_label(f'Probability density per unit area (scale: {scale})')
        texts = [f'{t * factor:.3g}' for t in ticks]
    cbar.set_ticks(ticks)
    cbar.set_ticklabels(texts)


def render_trajectory_image(image, extents, params, color_map, norm):
    fig = plt.figure(figsize=(8, 8), facecolor='gainsboro')
    ax = fig.add_subplot(111)
    img = ax.imshow(image, origin='lower', cmap=color_map, norm=norm, extent=extents,
                    interpolation='none')

    title = (f'Gumowski-Mira Map@ratwolf@2026\n'
             f'Params: a={params["a"]}, b={params["b"]}, c={params["c"]}, '
             f'start=({params["x0"]}, {params["y0"]}), n={params["n"]:_}')
    setup_plot(ax, title, 'X (Cartesian)', 'Y (Cartesian)')
    colorbar(fig, ax, img, norm, params['scale'], params.get('factor'))

    plt.tight_layout()
    plt.show()


def save_png(image, params, color_map, norm, directory=OUTPUT_DIR):
    # Raw picture only (no axes / colour bar), one image pixel per grid cell.
    suffix = '' if params['scale'] == 'linear' else f'_{params["scale"]}'
    if params.get('output') == 'density':
        suffix += '_density'
    name = (f'gm_num={params["n"]}_a={params["a"]}_b={params["b"]}_c={params["c"]}'
            f'_x0={params["x0"]}_y0={params["y0"]}{suffix}.png')
    try:
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, name)
        rgba = plt.get_cmap(color_map)(norm(image))
        # row 0 = bottom, as in imshow(origin='lower')
        plt.imsave(path, rgba, origin='lower')
        print(f'Image saved to: {path}')
        return path
    except OSError as e:
        print(f'Could not save image to {directory}: {e}')
        return None


def display_resource_usage(wall_seconds, pass_times):
    # ru_maxrss is in bytes on macOS but in kilobytes on Linux
    divisor = 1024.0 * 1024.0 if sys.platform == 'darwin' else 1024.0
    mem_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor

    print(f'Pass 1 (extents + checkpoints, serial): {pass_times[0]:.2f} s')
    print(f'Pass 2 (parallel plot):                 {pass_times[1]:.2f} s')
    print(f'Wall-clock time (compute): {wall_seconds:.2f} s')
    print(f'Memory (RAM): {mem_mb:.2f} MByte used (peak)')


def main(image_size=(1000, 1000), color_map='hot'):
    try:
        params = get_attractor_parameters()
        warm_up()

        # Wall-clock time: process_time() would add up the CPU time of ALL threads.
        start = time.perf_counter()
        density_mode = params['output'] == 'density'
        image, extents, pass_times = compute_trajectory_image(
            params['a'], params['b'], params['c'], params['n'], image_size,
            uniform_bins=density_mode, start=(params['x0'], params['y0']))
        wall = time.perf_counter() - start

        display_resource_usage(wall, pass_times)
        if density_mode:
            params['factor'] = density_factor(image, extents)
            h, w = image.shape
            cell = (extents[1] - extents[0]) / w * \
                (extents[3] - extents[2]) / h
            print(
                f'Check: sum(density) * cell area = {(image * params["factor"]).sum() * cell:.6f}')

        norm = make_norm(image, params['scale'])
        save_png(image, params, color_map, norm)
        render_trajectory_image(image, extents, params, color_map, norm)

    except Exception as e:
        print(f'An error occurred: {e}')


if __name__ == '__main__':
    main()
