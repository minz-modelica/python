import numpy as np
import matplotlib
matplotlib.use('TkAgg')  # Use interactive backend for plot display
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path as MplPath
import argparse
import sys
from pathlib import Path

# =============================================================================
# STEP 1: Create Hollow Letter Path with Open Bottom (Generalized)
# =============================================================================

def create_hollow_letter_open_bottom(character, x_offset=0, font_size=1.0, 
                                     font_name='sans-serif', font_weight='bold'):
    """
    Create a letter path with bottom opening by removing the bottom horizontal segment
    
    Finds the bottom horizontal segment, removes it, and reorders vertices so
    the path starts at one end of the opening and ends at the other
    """
    if len(character) != 1:
        raise ValueError(f"character must be a single character, got: '{character}'")
    
    # Get the font path
    text_path = TextPath((0, 0), character, size=font_size, 
                         prop=FontProperties(family=font_name, weight=font_weight))
    
    vertices = text_path.vertices.copy()
    codes = text_path.codes

    if len(vertices) == 0:
        raise ValueError(f"No path for '{character}'")

    def split_contours(path_vertices, path_codes):
        contours = []
        current = []

        if path_codes is None:
            return [path_vertices.copy()]

        for point, code in zip(path_vertices, path_codes):
            if code == MplPath.MOVETO:
                if current:
                    contours.append(np.array(current, dtype=float))
                    current = []
                current.append(point)
            elif code == MplPath.CLOSEPOLY:
                if current:
                    contours.append(np.array(current, dtype=float))
                    current = []
            else:
                current.append(point)

        if current:
            contours.append(np.array(current, dtype=float))

        return [c for c in contours if len(c) >= 2]

    def polygon_area(contour):
        x = contour[:, 0]
        y = contour[:, 1]
        return 0.5 * np.abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

    def circular_indices(count, start, end, step):
        indices = [start]
        idx = start
        while idx != end:
            idx = (idx + step) % count
            indices.append(idx)
        return indices

    def rotate_closed_contour(contour, start_idx):
        rotated = np.vstack([
            contour[start_idx:],
            contour[:start_idx],
            contour[start_idx:start_idx+1]
        ])
        return rotated

    def remove_consecutive_duplicates(path):
        if len(path) <= 1:
            return path
        keep = [0]
        for i in range(1, len(path)):
            if not np.allclose(path[i], path[keep[-1]]):
                keep.append(i)
        return path[keep]

    def choose_bridge_points(outer_path, inner_contour):
        outer_width = np.ptp(outer_path[:, 0]) if len(outer_path) > 0 else 0.0
        outer_height = np.ptp(outer_path[:, 1]) if len(outer_path) > 0 else 0.0
        inner_width = np.ptp(inner_contour[:, 0]) if len(inner_contour) > 0 else 0.0
        inner_height = np.ptp(inner_contour[:, 1]) if len(inner_contour) > 0 else 0.0
        scale = max(outer_width, outer_height, inner_width, inner_height, 1.0)
        axis_tol = max(1e-6, scale * 0.03)

        best = None
        for i, p_outer in enumerate(outer_path):
            for j, p_inner in enumerate(inner_contour):
                dx = abs(p_outer[0] - p_inner[0])
                dy = abs(p_outer[1] - p_inner[1])
                aligned = (dx <= axis_tol) or (dy <= axis_tol)
                # Prefer exact horizontal/vertical bridges; otherwise nearest pair
                score = (0 if aligned else 1, min(dx, dy), dx + dy)
                if best is None or score < best[0]:
                    best = (score, i, j, dx, dy)

        _, outer_idx, inner_idx, dx, dy = best
        prefer_axis = 'vertical' if dx <= dy else 'horizontal'
        return outer_idx, inner_idx, prefer_axis, axis_tol

    def build_bridge(p_outer, p_inner, prefer_axis, axis_tol):
        dx = abs(p_outer[0] - p_inner[0])
        dy = abs(p_outer[1] - p_inner[1])

        if dx <= axis_tol or dy <= axis_tol:
            return np.vstack([p_outer, p_inner])

        if prefer_axis == 'horizontal':
            corner = np.array([p_inner[0], p_outer[1]], dtype=float)
        else:
            corner = np.array([p_outer[0], p_inner[1]], dtype=float)

        return np.vstack([p_outer, corner, p_inner])

    contours = split_contours(vertices, codes)
    if len(contours) == 0:
        raise ValueError(f"No valid contours for '{character}'")

    # Use largest contour as the outer boundary; keep all other contours intact
    areas = [polygon_area(c) for c in contours]
    outer_idx = int(np.argmax(areas))
    outer = contours[outer_idx].copy()

    y_min = outer[:, 1].min()
    y_max = outer[:, 1].max()
    height = y_max - y_min
    bottom_thresh = y_min + height * 0.08

    count = len(outer)
    horiz_tol = max(1e-6, height * 0.03)

    # Find candidate bottom horizontal edges (between consecutive vertices)
    candidate_edges = []
    for idx in range(count):
        next_idx = (idx + 1) % count
        y1 = outer[idx, 1]
        y2 = outer[next_idx, 1]
        if y1 <= bottom_thresh and y2 <= bottom_thresh and abs(y1 - y2) <= horiz_tol:
            width = abs(outer[next_idx, 0] - outer[idx, 0])
            mean_y = 0.5 * (y1 + y2)
            candidate_edges.append((width, -mean_y, idx, next_idx))

    if candidate_edges:
        # If there are multiple bottom segments, cut only ONE segment:
        # choose the widest, and if tied, the lower one.
        _, _, cut_i, cut_j = max(candidate_edges, key=lambda item: (item[0], item[1]))

        # Build open contour by traversing the full loop EXCEPT the cut edge cut_i -> cut_j
        keep_indices = circular_indices(count, cut_j, cut_i, +1)
        outer_open = outer[keep_indices].copy()
    else:
        # Fallback: previous strategy using bottom extreme points
        bottom_indices = np.where(outer[:, 1] <= bottom_thresh)[0]
        if len(bottom_indices) < 2:
            result = np.vstack(contours)
            result[:, 0] += x_offset
            return result

        left_idx = int(bottom_indices[np.argmin(outer[bottom_indices, 0])])
        right_idx = int(bottom_indices[np.argmax(outer[bottom_indices, 0])])
        forward = circular_indices(count, left_idx, right_idx, +1)
        backward = circular_indices(count, left_idx, right_idx, -1)
        mean_forward_y = float(np.mean(outer[forward, 1]))
        mean_backward_y = float(np.mean(outer[backward, 1]))
        keep_indices = forward if mean_forward_y > mean_backward_y else backward
        outer_open = outer[keep_indices].copy()

    # Keep endpoints ordered left->right for consistency
    if outer_open[0, 0] > outer_open[-1, 0]:
        outer_open = outer_open[::-1].copy()

    # Force opening endpoints to exact bottom line
    outer_open[0, 1] = y_min
    outer_open[-1, 1] = y_min

    other_contours = [contours[i].copy() for i in range(len(contours)) if i != outer_idx]
    if other_contours:
        result = outer_open.copy()
        for contour in other_contours:
            if len(contour) < 2:
                continue

            outer_anchor_idx, inner_anchor_idx, prefer_axis, axis_tol = choose_bridge_points(result, contour)
            bridge = build_bridge(result[outer_anchor_idx], contour[inner_anchor_idx], prefer_axis, axis_tol)
            inner_loop = rotate_closed_contour(contour, inner_anchor_idx)

            prefix = result[:outer_anchor_idx + 1]
            suffix = result[outer_anchor_idx + 1:]

            result = np.vstack([
                prefix,
                bridge[1:],
                inner_loop[1:],
                bridge[-2::-1],
                suffix
            ])
            result = remove_consecutive_duplicates(result)
    else:
        result = outer_open

    result[:, 0] += x_offset
    return result


def create_hollow_S_open_bottom(x_offset=0, letter_height=0.45, stroke_width=0.035):
    """Backward compatibility wrapper"""
    return create_hollow_letter_open_bottom('S', x_offset=x_offset, font_size=letter_height)


def connect_letters(letters_data, spacing=0.05):
    """
    Connect multiple letters left to right and return to start
    
    Parameters:
    - letters_data: list of tuples (character, vertices)
    - spacing: gap between letters (default: 0.05)
    
    Returns:
    - combined_path: numpy array of complete path vertices
    """
    if len(letters_data) == 0:
        return np.array([])
    
    combined_segments = []
    current_x_offset = 0.0

    # Give every glyph the same horizontal slot based on the widest letter.
    # This keeps spacing visually uniform even when some letters are thin.
    letter_widths = [verts[:, 0].max() - verts[:, 0].min() for _, verts in letters_data]
    max_letter_width = max(letter_widths)

    # Use first letter opening line as global baseline
    first_vertices = letters_data[0][1]
    baseline_y = 0.5 * (first_vertices[0, 1] + first_vertices[-1, 1])
    
    # Process each letter
    for i, (char, vertices) in enumerate(letters_data):
        # Copy vertices to avoid modifying original
        letter_verts = vertices.copy()

        letter_min_x = float(letter_verts[:, 0].min())
        letter_width = float(letter_verts[:, 0].max() - letter_verts[:, 0].min())

        # Align letter opening to the same horizontal baseline
        current_opening_y = 0.5 * (letter_verts[0, 1] + letter_verts[-1, 1])
        y_offset = baseline_y - current_opening_y
        letter_verts[:, 1] += y_offset
        
        # Place letter in a fixed-width slot and center it horizontally.
        slot_padding = 0.5 * (max_letter_width - letter_width)
        letter_verts[:, 0] += current_x_offset - letter_min_x + slot_padding
        
        combined_segments.append(letter_verts)
        
        # Advance by the shared slot width so every letter occupies the same space.
        current_x_offset += max_letter_width + spacing
    
    # Concatenate all letter paths
    combined_path = np.vstack(combined_segments)
    
    # Add return path to start point (close the loop)
    # From last point back to first point
    start_point = combined_path[0:1]  # Keep as 2D array
    combined_path = np.vstack([combined_path, start_point])
    
    return combined_path


def plot_connected_letters(vertices, title='Connected Letters', save_path=None, show_plot=False):
    """Plot the complete connected letter path"""
    fig, ax = plt.subplots(figsize=(16, 8))
    
    # Plot path
    ax.plot(vertices[:, 0], vertices[:, 1], 'b-', linewidth=2, label='Path')
    
    # Mark start point
    ax.plot(vertices[0, 0], vertices[0, 1], 'go', markersize=15, label='Start/End', zorder=5)
    
    # Arrows showing direction
    n_arrows = 20
    arrow_indices = np.linspace(0, len(vertices)-2, n_arrows, dtype=int)
    for idx in arrow_indices:
        dx, dy = vertices[idx+1] - vertices[idx]
        if np.linalg.norm([dx, dy]) > 0.001:  # Skip very small movements
            ax.arrow(vertices[idx, 0], vertices[idx, 1], dx*0.5, dy*0.5,
                    head_width=0.02, head_length=0.015, fc='orange', ec='orange', alpha=0.6)
    
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize=10)
    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n✓ Saved: {save_path}")
    
    if show_plot:
        plt.show(block=True)
    
    plt.close(fig)
    
    return fig, ax


def validate_hollow_open_letter(vertices, letter_name='Letter'):
    """
    Validate letter path with bottom opening
    
    Checks for valid path with start and end points at bottom
    """
    if len(vertices) < 3:
        return False, f"Path too short: {len(vertices)} vertices"
    
    if np.any(np.isnan(vertices)) or np.any(np.isinf(vertices)):
        return False, "Path contains NaN or Inf"
    
    # Check start and end are at the bottom (same y-coordinate)
    start_y, end_y = vertices[0, 1], vertices[-1, 1]
    if not np.isclose(start_y, end_y, atol=0.01):
        return False, f"Start and end not at same level (y_diff: {abs(start_y - end_y):.4f})"
    
    # Check horizontal opening (start left of end)
    opening_width = vertices[-1, 0] - vertices[0, 0]
    if opening_width <= 0:
        return False, f"Invalid opening: start should be left of end"
    
    # Check decent height  
    y_range = vertices[:, 1].max() - vertices[:, 1].min()
    x_range = vertices[:, 0].max() - vertices[:, 0].min()
    
    if y_range < 0.01:
        return False, f"Letter too flat: {y_range:.4f}"
    
    return True, f"✓ Valid '{letter_name}': {len(vertices)} vertices, opening: {opening_width:.3f}, height: {y_range:.3f}"


def plot_single_letter(vertices, title='Letter', save_path=None, show_plot=False):
    """Plot a single letter path"""
    fig, ax = plt.subplots(figsize=(8, 10))
    
    # Plot path
    ax.plot(vertices[:, 0], vertices[:, 1], 'b-', linewidth=2, label='Path')
    
    # Mark start and end points
    ax.plot(vertices[0, 0], vertices[0, 1], 'go', markersize=12, label='Start', zorder=5)
    ax.plot(vertices[-1, 0], vertices[-1, 1], 'ro', markersize=12, label='End', zorder=5)
    
    # Show the bottom opening with a dashed line
    ax.plot([vertices[0, 0], vertices[-1, 0]], [vertices[0, 1], vertices[-1, 1]], 
            'r--', linewidth=2, alpha=0.5, label='Bottom Opening')
    
    # Arrows showing direction
    n_arrows = 8
    for i in np.linspace(0, len(vertices)-2, n_arrows, dtype=int):
        dx, dy = vertices[i+1] - vertices[i]
        ax.arrow(vertices[i, 0], vertices[i, 1], dx*0.5, dy*0.5,
                head_width=0.015, head_length=0.01, fc='orange', ec='orange', alpha=0.6)
    
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best', fontsize=8)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  ✓ Saved: {save_path}")
    
    if show_plot:
        plt.show(block=True)
    
    plt.close(fig)


def plot_all_letters_summary(letters_data, save_path='step1_all_letters_summary.png'):
    """Summary plot of all letters"""
    n = len(letters_data)
    fig, axes = plt.subplots(1, n, figsize=(4*n, 5))
    
    if n == 1:
        axes = [axes]
    
    for (char, verts), ax in zip(letters_data, axes):
        ax.plot(verts[:, 0], verts[:, 1], 'b-', linewidth=2)
        # Show start and end points
        ax.plot(verts[0, 0], verts[0, 1], 'go', markersize=8, zorder=5)
        ax.plot(verts[-1, 0], verts[-1, 1], 'ro', markersize=8, zorder=5)
        # Show bottom opening
        ax.plot([verts[0, 0], verts[-1, 0]], [verts[0, 1], verts[-1, 1]], 
                'r--', linewidth=1.5, alpha=0.5)
        
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_title(f"'{char}'", fontsize=12, fontweight='bold')
    
    plt.suptitle("Letters with Bottom Opening - 'Saber'", fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Summary: {save_path}")
    plt.close(fig)


# =============================================================================
# STEP 3: Fourier Transform and Animation
# =============================================================================

def resample_path_uniform(path, num_samples):
    """
    Resample a path to num_samples evenly-spaced points by arc length.

    Raw TextPath vertices are irregularly spaced (straight edges may have
    only 2 endpoints while curves have many).  Feeding unevenly-spaced
    samples to FFT distorts every frequency bin.

    Steps:
      1. Compute cumulative arc-length along the path.
      2. Build a uniform grid of num_samples values from 0 → total length.
      3. Linearly interpolate x and y at each uniform position.

    The result has points equally spaced in distance, which is the
    prerequisite for a valid DFT and eliminates spectral leakage.
    """
    deltas = np.diff(path, axis=0)
    seg_lengths = np.hypot(deltas[:, 0], deltas[:, 1])
    cumlen = np.concatenate([[0.0], np.cumsum(seg_lengths)])
    total_len = cumlen[-1]
    if total_len == 0:
        return path
    uniform = np.linspace(0.0, total_len, num_samples, endpoint=False)
    x_new = np.interp(uniform, cumlen, path[:, 0])
    y_new = np.interp(uniform, cumlen, path[:, 1])
    return np.column_stack([x_new, y_new])


def compute_fourier_coefficients(path, num_freqs, num_samples=None):
    """
    Compute Fourier coefficients with arc-length-uniform resampling.

    The raw path may have only ~184 points, capping usable FFT bins at ~92
    regardless of how large num_freqs is.  By resampling to num_samples
    (default: next power-of-2 above 4*num_freqs, min 1024) we decouple FFT
    resolution from the raw vertex count, so num_freqs=500 genuinely adds
    accuracy.

    Args:
        path       : numpy array (N, 2)
        num_freqs  : frequency components to keep
        num_samples: uniform sample count before FFT (None = auto)

    Returns:
        coefficients : list of (freq, complex_coef, magnitude), sorted by freq
        resampled    : the uniformly-resampled path used for FFT
    """
    if num_samples is None:
        target = max(1024, num_freqs * 4)
        num_samples = int(2 ** np.ceil(np.log2(target)))

    # Cap at Nyquist limit
    num_freqs = min(num_freqs, num_samples // 2)

    resampled = resample_path_uniform(path, num_samples)

    complex_path = resampled[:, 0] + 1j * resampled[:, 1]
    fft_values = np.fft.fft(complex_path) / num_samples

    freqs      = np.fft.fftshift(np.fft.fftfreq(num_samples)) * num_samples
    fft_shifted = np.fft.fftshift(fft_values)
    magnitudes  = np.abs(fft_shifted)

    top_indices = np.argsort(magnitudes)[::-1][:num_freqs]
    coefficients = [
        (int(freqs[i]), fft_shifted[i], magnitudes[i])
        for i in top_indices
    ]
    coefficients.sort(key=lambda x: x[0])

    return coefficients, resampled


def build_xy_expressions(coefficients, precision=4, max_terms=None):
    """Build parametric expressions x(t), y(t) from Fourier coefficients.

    Using c_k = a_k + i b_k and e^{i 2πkt}, the real/imag parts are:
      x(t) += a_k cos(2πkt) - b_k sin(2πkt)
      y(t) += a_k sin(2πkt) + b_k cos(2πkt)
    """
    eps = 1e-12

    ranked = sorted(coefficients, key=lambda item: item[2], reverse=True)
    if max_terms is not None:
        ranked = ranked[:max_terms]
    ranked = sorted(ranked, key=lambda item: item[0])

    x_terms = []
    y_terms = []

    for freq, coef, _ in ranked:
        a = float(np.real(coef))
        b = float(np.imag(coef))

        if freq == 0:
            if abs(a) > eps:
                x_terms.append((a, None))
            if abs(b) > eps:
                y_terms.append((b, None))
            continue

        omega = f"2*pi*{freq}*t"
        if abs(a) > eps:
            x_terms.append((a, f"cos({omega})"))
            y_terms.append((a, f"sin({omega})"))
        if abs(b) > eps:
            x_terms.append((-b, f"sin({omega})"))
            y_terms.append((b, f"cos({omega})"))

    def format_expression(terms):
        if len(terms) == 0:
            return "0"

        parts = []
        for idx, (coef, basis) in enumerate(terms):
            if abs(coef) <= eps:
                continue

            sign = "-" if coef < 0 else "+"
            abs_coef = abs(coef)

            if basis is None:
                chunk = f"{abs_coef:.{precision}f}"
            else:
                chunk = f"{abs_coef:.{precision}f}*{basis}"

            if idx == 0:
                parts.append(f"-{chunk}" if coef < 0 else chunk)
            else:
                parts.append(f" {sign} {chunk}")

        return "".join(parts) if parts else "0"

    x_expr = format_expression(x_terms)
    y_expr = format_expression(y_terms)
    return x_expr, y_expr


def animate_fourier_epicycles(path, num_freqs=50, num_frames=200,
                               save_path=None, fps=30, draw_color='red',
                               num_anim_freqs=None):
    """
    Create animated drawing using Fourier epicycles
    
    Args:
        path          : numpy array of shape (N, 2) with x, y coordinates
        num_freqs     : number of frequency components to compute (affects path accuracy)
        num_frames    : number of animation frames
        save_path     : path to save animation (None = display only)
        fps           : frames per second
        draw_color    : colour of the pencil dot and drawn character (default: 'red')
        num_anim_freqs: how many of the most important frequencies to SHOW in the
                        epicycle animation (default: None = same as num_freqs).
                        Smaller values → fewer/larger circles, coarser drawing.
    
    Returns:
        animation object
    """
    print(f"\nComputing Fourier coefficients ({num_freqs} frequencies)...")

    # Roll the path so start/end is the vertex closest to the bounding-box centre.
    # This centres the DC offset arm in the square view and maximises the visible
    # area for all the rotating epicycles.
    bbox_cx = 0.5 * (path[:, 0].min() + path[:, 0].max())
    bbox_cy = 0.5 * (path[:, 1].min() + path[:, 1].max())
    dists = np.hypot(path[:, 0] - bbox_cx, path[:, 1] - bbox_cy)
    start_idx = int(np.argmin(dists))
    # Exclude the last point if it duplicates the first (closed loop)
    if np.allclose(path[0], path[-1]) and len(path) > 1:
        core = path[:-1]
        rolled = np.roll(core, -start_idx, axis=0)
        rolled_path = np.vstack([rolled, rolled[:1]])   # re-close the loop
    else:
        rolled_path = np.roll(path, -start_idx, axis=0)

    # Shift so the start/end point is exactly at the origin (0, 0).
    origin = rolled_path[0].copy()
    rolled_path = rolled_path - origin
    print(f"  - Start/end rolled & shifted to origin (was "
          f"({origin[0]:.3f}, {origin[1]:.3f}) → (0.000, 0.000))")

    coefficients, resampled = compute_fourier_coefficients(rolled_path, num_freqs)
    num_samples = len(resampled)

    print(f"✓ Coefficients computed")
    print(f"  - Resampled path: {num_samples} points (was {len(path)})")
    print(f"  - Frequencies kept: {len(coefficients)}")
    print(f"  - Animation frames: {num_frames}")
    print(f"  - Top 5 frequencies by magnitude:")
    sorted_by_mag = sorted(coefficients, key=lambda x: x[2], reverse=True)
    for i, (freq, coef, mag) in enumerate(sorted_by_mag[:5]):
        print(f"    {i+1}. freq={freq:3d}, magnitude={mag:.4f}")

    # Select which frequencies to SHOW in the epicycle animation.
    # num_anim_freqs <= num_freqs: keep only the most important (by magnitude).
    if num_anim_freqs is not None and num_anim_freqs < len(coefficients):
        anim_coefficients = sorted(coefficients, key=lambda x: x[2], reverse=True)[:num_anim_freqs]
        # Re-sort by frequency index so the arm chain is drawn in a consistent order.
        anim_coefficients = sorted(anim_coefficients, key=lambda x: x[0])
        print(f"  - Animation epicycles: top {num_anim_freqs} by magnitude "
              f"(out of {len(coefficients)} computed)")
    else:
        anim_coefficients = coefficients
        print(f"  - Animation epicycles: all {len(anim_coefficients)} computed frequencies")

    # Build and export parametric expressions x(t), y(t) using exactly the
    # same coefficient set that drives the animation (anim_coefficients).
    n_anim = len(anim_coefficients)
    x_expr_full, y_expr_full = build_xy_expressions(anim_coefficients, precision=6, max_terms=None)

    print(f"\nParametric equations ({n_anim} animation terms):")
    # Print a compact preview: up to 24 terms in lower precision for readability.
    x_expr_preview, y_expr_preview = build_xy_expressions(anim_coefficients, precision=4, max_terms=24)
    print(f"x(t) = {x_expr_preview}")
    print(f"y(t) = {y_expr_preview}")
    if n_anim > 24:
        print(f"  ... ({n_anim - 24} more terms — see saved file for full expression)")

    if save_path:
        expr_path = str(Path(save_path).with_suffix("")) + "_expressions.txt"
    else:
        expr_path = "fourier_expressions.txt"

    with open(expr_path, "w", encoding="utf-8") as f:
        f.write(f"Fourier parametric equations  ({n_anim} terms)\n")
        f.write("t in [0, 1)\n\n")
        f.write("x(t) =\n")
        f.write(x_expr_full + "\n\n")
        f.write("y(t) =\n")
        f.write(y_expr_full + "\n")

    print(f"  - Saved full expressions: {expr_path}")
    
    # Setup single combined figure — square so circles are never clipped
    fig, ax = plt.subplots(1, 1, figsize=(14, 14))
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_title('Fourier Epicycles', fontsize=16, fontweight='bold')

    # Reference outline on the combined plot
    ax.plot(resampled[:, 0], resampled[:, 1], 'b-', alpha=0.22, linewidth=1.1)

    # Compute the total epicycle reach: DC offset + sum of all radii.
    # This ensures the outermost rotating circle always stays inside the view.
    dc_x = sum(c.real for _, c, _ in anim_coefficients)
    dc_y = sum(c.imag for _, c, _ in anim_coefficients)
    total_radius = sum(m for _, _, m in anim_coefficients)  # sum of all magnitudes

    # Centre the view on the bounding-box centre of the resampled path
    path_cx = 0.5 * (resampled[:, 0].min() + resampled[:, 0].max())
    path_cy = 0.5 * (resampled[:, 1].min() + resampled[:, 1].max())

    # Tight zoom: fit the path + its own half-extent as margin (avoids blank space).
    # This is much smaller than total_radius (sum of all circle radii) which would
    # produce excessive empty space around the letters.
    path_half_w = 0.5 * (resampled[:, 0].max() - resampled[:, 0].min())
    path_half_h = 0.5 * (resampled[:, 1].max() - resampled[:, 1].min())
    content_half = max(path_half_w, path_half_h)
    margin = max(content_half * 0.15, 0.05)   # 15 % padding, minimum 0.05
    half_extent = content_half + margin

    ax.set_xlim(path_cx - half_extent, path_cx + half_extent)
    ax.set_ylim(path_cy - half_extent, path_cy + half_extent)

    # Initialize drawing elements — all on the same axis
    circles = []
    lines = []
    for _ in range(len(anim_coefficients)):
        circle, = ax.plot([], [], color='gray', alpha=0.30, linewidth=0.7)
        circles.append(circle)
        line, = ax.plot([], [], color='gray', alpha=0.45, linewidth=1.1)  # arm
        lines.append(line)

    current_point, = ax.plot([], [], 'o', color=draw_color, markersize=6, zorder=10)
    traced_line, = ax.plot([], [], '-', color=draw_color, linewidth=2)
    traced_points = []

    def compute_position(t):
        """Compute position at time t using epicycle formula"""
        pos = 0j
        epicycle_positions = [0j]  # Start at origin
        
        for freq, coef, _ in anim_coefficients:
            # Add this epicycle's contribution
            rotation = np.exp(2j * np.pi * freq * t)
            pos += coef * rotation
            epicycle_positions.append(pos)
        
        return pos, epicycle_positions
    
    def init():
        """Initialize animation"""
        for circle in circles:
            circle.set_data([], [])
        for line in lines:
            line.set_data([], [])
        current_point.set_data([], [])
        traced_line.set_data([], [])
        return circles + lines + [current_point, traced_line]
    
    def animate(frame):
        """Update animation at each frame"""
        t = frame / num_frames
        
        # Compute current position and all epicycle centers
        pos, epicycle_positions = compute_position(t)
        
        # Draw epicycles (circles)
        for i, (freq, coef, _) in enumerate(anim_coefficients):
            center = epicycle_positions[i]
            radius = abs(coef)
            
            # Draw circle
            theta = np.linspace(0, 2*np.pi, 50)
            circle_x = center.real + radius * np.cos(theta)
            circle_y = center.imag + radius * np.sin(theta)
            circles[i].set_data(circle_x, circle_y)
            
            # Draw line from center to next position
            if i < len(epicycle_positions) - 1:
                lines[i].set_data(
                    [center.real, epicycle_positions[i+1].real],
                    [center.imag, epicycle_positions[i+1].imag]
                )
        
        # Update current point
        current_point.set_data([pos.real], [pos.imag])
        
        # Update traced path
        traced_points.append((pos.real, pos.imag))
        if len(traced_points) > 1:
            traced_array = np.array(traced_points)
            traced_line.set_data(traced_array[:, 0], traced_array[:, 1])
        
        return circles + lines + [current_point, traced_line]
    
    print(f"\nCreating animation ({num_frames} frames at {fps} fps)...")
    anim = FuncAnimation(fig, animate, init_func=init, 
                        frames=num_frames, interval=1000/fps, 
                        blit=True, repeat=True)
    
    # Save or display animation
    if save_path:
        print(f"Saving animation to {save_path}...")
        anim.save(save_path, writer='pillow', fps=fps, dpi=100)
        print(f"✓ Animation saved: {save_path}")
        plt.close(fig)
    else:
        print("Displaying animation (close window to exit)...")
        plt.show()
    
    return anim


def test_step1(text='Saber'):
    """Test all letters in the given text"""
    print("="*60)
    print(f"STEP 1 TEST: Letter Paths with Bottom Opening - '{text}'")
    print("="*60)
    
    test_chars = list(text)
    letters_data = []
    
    for char in test_chars:
        print(f"\n{char}:")
        
        try:
            vertices = create_hollow_letter_open_bottom(char, font_size=1.0)
            print(f"  Generated {len(vertices)} points")
            
            is_valid, msg = validate_hollow_open_letter(vertices, char)
            print(f"  {msg}")
            
            if not is_valid:
                print(f"  ❌ FAILED")
                continue
            
            plot_single_letter(vertices, title=f"Letter '{char}' with Bottom Opening",
                             save_path=f'step1_hollow_{char}.png')
            letters_data.append((char, vertices))
            
        except Exception as e:
            print(f"  ❌ Error: {e}")
    
    if letters_data:
        plot_all_letters_summary(letters_data)
    
    print("\n" + "="*60)
    print(f"✓ Completed {len(letters_data)}/{len(test_chars)} letters")
    print("="*60)
    print("\nReview the plots:")
    for c, _ in letters_data:
        print(f"  - step1_hollow_{c}.png")
    print("  - step1_all_letters_summary.png")
    
    return letters_data


def test_step2(text='Saber'):
    """Test connecting all letters into a single path"""
    print("\n\n" + "="*60)
    print(f"STEP 2 TEST: Connect All Letters - '{text}'")
    print("="*60)
    
    # Get letters from step 1
    letters_data = test_step1(text)
    
    if not letters_data:
        print("\n❌ No letters to connect!")
        return False
    
    print(f"\n\nConnecting {len(letters_data)} letters...")
    
    # Connect all letters
    connected_path = connect_letters(letters_data, spacing=0.05)
    
    # Print statistics
    print(f"\n✓ Connected path created:")
    print(f"  - Total vertices: {len(connected_path)}")
    print(f"  - Path bounds: x=[{connected_path[:, 0].min():.3f}, {connected_path[:, 0].max():.3f}], " +
          f"y=[{connected_path[:, 1].min():.3f}, {connected_path[:, 1].max():.3f}]")
    print(f"  - Start point: ({connected_path[0, 0]:.3f}, {connected_path[0, 1]:.3f})")
    print(f"  - End point: ({connected_path[-1, 0]:.3f}, {connected_path[-1, 1]:.3f})")
    
    # Verify it's a closed loop
    is_closed = np.allclose(connected_path[0], connected_path[-1])
    print(f"  - Closed loop: {'✓ Yes' if is_closed else '✗ No'}")
    
    # Plot and save
    plot_connected_letters(connected_path, 
                          title=f"Connected Letters - '{text}'",
                          save_path=f'step2_connected_{text.lower()}.png',
                          show_plot=False)
    
    print("\n" + "="*60)
    print("✓ Step 2 Complete")
    print("="*60)
    print("\nReview the plot:")
    print(f"  - step2_connected_{text.lower()}.png")
    
    return connected_path


def test_step3(text='Saber', num_freqs=100, num_frames=300, save_path=None,
               draw_color='red', num_anim_freqs=None):
    """Test Fourier transform and animation"""
    print("\n\n" + "="*60)
    print(f"STEP 3 TEST: Fourier Animation - '{text}'")
    print("="*60)
    
    # Get connected path from step 2
    connected_path = test_step2(text)
    
    if connected_path is None or len(connected_path) == 0:
        print("\n❌ No path to animate!")
        return False
    
    print(f"\n\nStarting Fourier animation...")
    print(f"  - Path vertices: {len(connected_path)}")
    print(f"  - Frequencies: {num_freqs}")
    if num_anim_freqs is not None:
        print(f"  - Animation epicycles: {num_anim_freqs} (top by magnitude)")
    print(f"  - Frames: {num_frames}")
    
    # Create animation
    try:
        animate_fourier_epicycles(
            connected_path,
            num_freqs=num_freqs,
            num_frames=num_frames,
            save_path=save_path,
            fps=30,
            draw_color=draw_color,
            num_anim_freqs=num_anim_freqs
        )
        
        print("\n" + "="*60)
        print("✓ Step 3 Complete")
        print("="*60)
        if save_path:
            print("\nReview the animation:")
            print(f"  - {save_path}")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Animation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main function with command-line argument support"""
    parser = argparse.ArgumentParser(
        description='Generate Fourier epicycle animation from text',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  python exam1.py                           # Animate "Saber" with 100 freqs, display only
  python exam1.py --text "Hello"            # Animate "Hello"
  python exam1.py --num-freqs 500           # Use 500 frequency components
  python exam1.py --output animation.gif    # Save to GIF file
  python exam1.py --text "AI" --num-freqs 200 --output ai.gif
        ''')
    
    parser.add_argument('--text', type=str, default='Saber',
                        help='Text to animate (default: "Saber")')
    parser.add_argument('--num-freqs', type=int, default=100,
                        help='Number of frequency components (default: 100)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output GIF path (default: None = display only)')
    parser.add_argument('--num-frames', type=int, default=300,
                        help='Number of animation frames (default: 300)')
    parser.add_argument('--color', type=str, default='red',
                        help='Color of pencil dot and drawn character (default: red)')
    parser.add_argument('--num-anim-freqs', type=int, default=None,
                        help='Frequencies to SHOW as epicycles in the animation '
                             '(default: same as --num-freqs). Use a smaller number '
                             'to visualise only the most important harmonics.')

    args = parser.parse_args()

    # Resolve num_anim_freqs: clamp to num_freqs if the user specified more.
    num_anim_freqs = args.num_anim_freqs
    if num_anim_freqs is not None and num_anim_freqs > args.num_freqs:
        print(f"Warning: --num-anim-freqs ({num_anim_freqs}) > --num-freqs "
              f"({args.num_freqs}); clamping to {args.num_freqs}.")
        num_anim_freqs = args.num_freqs

    print("\n" + "="*60)
    print("FOURIER EPICYCLE ANIMATION")
    print("="*60)
    print(f"Text:             {args.text}")
    print(f"Frequencies:      {args.num_freqs}")
    print(f"Anim epicycles:   {num_anim_freqs if num_anim_freqs is not None else args.num_freqs} "
          f"{'(all)' if num_anim_freqs is None else '(top by magnitude)'}")
    print(f"Frames:           {args.num_frames}")
    print(f"Color:            {args.color}")
    print(f"Output:           {args.output if args.output else 'Screen display only'}")
    print("="*60)

    success = test_step3(
        text=args.text,
        num_freqs=args.num_freqs,
        num_frames=args.num_frames,
        save_path=args.output,
        draw_color=args.color,
        num_anim_freqs=num_anim_freqs
    )
    
    if success:
        print("\n✓ All steps complete - animation ready!")
    else:
        print("\n⚠ Test failed - review output")
    
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
