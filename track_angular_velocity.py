"""
Beyblade Angular Velocity Tracker — STFT Kymograph Method
==========================================================
Instead of comparing consecutive frames (which fails due to motion blur),
this builds a kymograph (orange intensity along a ring vs time) and uses
STFT to detect the oscillation frequency of orange dots passing each point.

Steps:
  1. Detect beyblade center in all frames (smooth trajectory)
  2. Build kymograph: continuous "orangeness" score sampled along a ring
  3. STFT analysis: find dominant frequency at each time → RPM
  4. Try multiple ring radii, pick the one with strongest signal
"""

import cv2
import numpy as np
import json
import sys
import os
from scipy.signal import stft as scipy_stft

VIDEO_PATH = sys.argv[1] if len(sys.argv) > 1 else "IMG_0804.mov"
DEBUG_DIR = "debug_frames"
os.makedirs(DEBUG_DIR, exist_ok=True)

# ===== Slow-mo settings =====
# iPhone 16 slow-mo captures at 240fps but exports at 30fps playback.
# ACTUAL_FPS is the real capture rate — used for frequency→RPM conversion.
ACTUAL_FPS = 240
TRIM_START_S = 4.0  # skip first N seconds (normal-speed portion)
TRIM_END_S = 4.0    # skip last N seconds (normal-speed portion)

# ===== Color detection =====
LOWER_ORANGE = np.array([5, 150, 150])
UPPER_ORANGE = np.array([25, 255, 255])
LOWER_BLUE = np.array([95, 60, 60])
UPPER_BLUE = np.array([135, 255, 255])

# ===== Ring sampling =====
NUM_RING_ANGLES = 360
ring_angles = np.linspace(0, 2 * np.pi, NUM_RING_ANGLES, endpoint=False)
RING_FRACS = [0.40, 0.50, 0.60, 0.70, 0.80]  # try multiple radii

# ===== STFT parameters =====
STFT_NPERSEG = 512   # at 240fps actual → freq resolution ~0.47 Hz
STFT_NOVERLAP = 500  # high overlap for smooth time axis

# ===== Smoothing =====
SMOOTH_CENTER_W = 31


def detect_beyblade(frame):
    """Detect beyblade center and radius using orange+blue color mask."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask_o = cv2.inRange(hsv, LOWER_ORANGE, UPPER_ORANGE)
    mask_b = cv2.inRange(hsv, LOWER_BLUE, UPPER_BLUE)
    mask = cv2.bitwise_or(mask_o, mask_b)

    k_close = np.ones((5, 5), np.uint8)
    k_open = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    big = [c for c in contours if cv2.contourArea(c) > 50]
    if not big:
        return None, 0

    largest = max(big, key=cv2.contourArea)
    (ax, ay), _ = cv2.minEnclosingCircle(largest)
    nearby = [c for c in big
              if np.sqrt((cv2.minEnclosingCircle(c)[0][0] - ax) ** 2 +
                         (cv2.minEnclosingCircle(c)[0][1] - ay) ** 2) < 120]

    all_pts = np.vstack(nearby) if nearby else np.vstack([largest])
    (cx, cy), radius = cv2.minEnclosingCircle(all_pts)

    # Moment refinement
    cmask = np.zeros(mask.shape, np.uint8)
    cv2.circle(cmask, (int(cx), int(cy)), int(radius * 1.3), 255, -1)
    local = cv2.bitwise_and(mask, cmask)
    M = cv2.moments(local)
    if M["m00"] > 0:
        cx = M["m10"] / M["m00"]
        cy = M["m01"] / M["m00"]

    return (cx, cy), radius


def smooth_1d(arr, w):
    """Uniform filter smoothing with edge padding."""
    kernel = np.ones(w) / w
    pad = w // 2
    padded = np.pad(arr, pad, mode='edge')
    return np.convolve(padded, kernel, mode='valid')[:len(arr)]


def compute_orange_score(frame):
    """Compute continuous 'orangeness' score (0-1) for each pixel."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h = hsv[..., 0].astype(np.float32)   # 0-180
    s = hsv[..., 1].astype(np.float32) / 255.0
    v = hsv[..., 2].astype(np.float32) / 255.0

    # Gaussian hue proximity to orange center (H≈15 in OpenCV 0-180 range)
    hue_diff = np.abs(h - 15.0)
    hue_diff = np.minimum(hue_diff, 180.0 - hue_diff)
    hue_score = np.exp(-hue_diff ** 2 / (2 * 10.0 ** 2))

    return hue_score * s * v


def sample_ring(score_map, cx, cy, radius, frac):
    """Sample score_map along a ring at frac * radius from center."""
    h, w = score_map.shape
    r = radius * frac
    xs = np.clip(cx + r * np.cos(ring_angles), 0, w - 1).astype(np.float32)
    ys = np.clip(cy + r * np.sin(ring_angles), 0, h - 1).astype(np.float32)
    ring = cv2.remap(score_map, xs.reshape(1, -1), ys.reshape(1, -1),
                     cv2.INTER_LINEAR).flatten()
    return ring


def stft_analysis(kymo, fps):
    """Run STFT on multiple angular columns of the kymograph, average power."""
    n_avg_angles = 36  # sample every 10°
    angle_indices = np.linspace(0, NUM_RING_ANGLES, n_avg_angles,
                                endpoint=False, dtype=int)

    spec_sum = None
    for ai in angle_indices:
        sig = kymo[:, ai].copy()
        sig -= np.mean(sig)
        f, t_s, Zxx = scipy_stft(sig, fs=fps, nperseg=STFT_NPERSEG,
                                  noverlap=STFT_NOVERLAP, window='hann')
        power = np.abs(Zxx) ** 2
        if spec_sum is None:
            spec_sum = power
        else:
            spec_sum += power

    spec_avg = spec_sum / n_avg_angles
    return f, t_s, spec_avg


def extract_dominant_frequency(f, spec, f_min=1.0):
    """Extract dominant frequency and confidence at each time step."""
    f_mask = f >= f_min
    f_masked = f[f_mask]
    spec_masked = spec[f_mask, :]

    n_times = spec_masked.shape[1]
    dom_freq = np.zeros(n_times)
    confidence = np.zeros(n_times)

    for j in range(n_times):
        col = spec_masked[:, j]
        peak_idx = np.argmax(col)
        dom_freq[j] = f_masked[peak_idx]

        # Sub-bin parabolic interpolation
        if 0 < peak_idx < len(f_masked) - 1:
            left = col[peak_idx - 1]
            center = col[peak_idx]
            right = col[peak_idx + 1]
            denom = 2 * (2 * center - left - right)
            if abs(denom) > 1e-10:
                delta = (left - right) / denom
                df = f_masked[1] - f_masked[0]
                dom_freq[j] += delta * df

        # Confidence: peak power / total power
        total = np.sum(col)
        confidence[j] = col[peak_idx] / (total + 1e-10)

    return dom_freq, confidence


def main():
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"Error: cannot open '{VIDEO_PATH}'")
        sys.exit(1)

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_raw = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Trim normal-speed portions at start/end
    trim_start = int(TRIM_START_S * video_fps)
    trim_end = int(TRIM_END_S * video_fps)
    frame_start = trim_start
    frame_end = total_raw - trim_end
    total = frame_end - frame_start

    # Use actual capture FPS for frequency analysis
    fps = ACTUAL_FPS

    print(f"Video: {VIDEO_PATH}")
    print(f"Video FPS: {video_fps:.2f} | Actual capture FPS: {fps}")
    print(f"Raw frames: {total_raw} | After trim: {total} "
          f"(frames {frame_start}-{frame_end})")
    print(f"Real duration: {total / fps:.2f}s")
    print(f"Max measurable freq (Nyquist): {fps / 2:.1f} Hz")
    print(f"  → Max RPM (2 dots/rev): {fps / 2 / 2 * 60:.0f} RPM")
    print(f"  → Max RPM (1 dot/rev):  {fps / 2 * 60:.0f} RPM\n")

    # ======== Pass 1: Detect beyblade centers ========
    print("Pass 1/3: Detecting beyblade centers ...")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_start)
    raw_cx, raw_cy, raw_r = [], [], []
    for i in range(total):
        ret, frame = cap.read()
        if not ret:
            break
        c, r = detect_beyblade(frame)
        if c:
            raw_cx.append(c[0]); raw_cy.append(c[1]); raw_r.append(r)
        else:
            raw_cx.append(np.nan); raw_cy.append(np.nan); raw_r.append(np.nan)
        if i % 200 == 0:
            status = f"({c[0]:.0f},{c[1]:.0f}) r={r:.0f}" if c else "NOT FOUND"
            print(f"  Frame {i}: {status}")

    cx_a = np.array(raw_cx, dtype=float)
    cy_a = np.array(raw_cy, dtype=float)
    r_a = np.array(raw_r, dtype=float)

    valid = ~np.isnan(cx_a)
    n_valid = np.sum(valid)
    print(f"  Detected in {n_valid}/{total} frames")

    if n_valid < 10:
        print("Error: beyblade found in too few frames!")
        sys.exit(1)

    idx = np.arange(len(cx_a))
    cx_a = np.interp(idx, idx[valid], cx_a[valid])
    cy_a = np.interp(idx, idx[valid], cy_a[valid])
    r_a = np.interp(idx, idx[valid], r_a[valid])

    cx_a = smooth_1d(cx_a, SMOOTH_CENTER_W)
    cy_a = smooth_1d(cy_a, SMOOTH_CENTER_W)
    r_a = smooth_1d(r_a, SMOOTH_CENTER_W)

    print(f"  Smoothed radius: {r_a.mean():.0f} ± {r_a.std():.1f} px")

    # ======== Pass 2: Build kymographs at multiple radii ========
    print("\nPass 2/3: Building kymographs ...")
    kymographs = {frac: np.zeros((total, NUM_RING_ANGLES)) for frac in RING_FRACS}

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_start)
    for i in range(total):
        ret, frame = cap.read()
        if not ret:
            break
        score = compute_orange_score(frame)
        for frac in RING_FRACS:
            kymographs[frac][i, :] = sample_ring(score, cx_a[i], cy_a[i], r_a[i], frac)

        # Save debug frames
        if i % 60 == 0:
            vis = frame.copy()
            cv2.circle(vis, (int(cx_a[i]), int(cy_a[i])), int(r_a[i]), (0, 255, 0), 2)
            for frac in RING_FRACS:
                cv2.circle(vis, (int(cx_a[i]), int(cy_a[i])),
                           int(r_a[i] * frac), (255, 255, 0), 1)
            cv2.circle(vis, (int(cx_a[i]), int(cy_a[i])), 4, (0, 0, 255), -1)
            cv2.putText(vis, f"Frame {i}", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imwrite(os.path.join(DEBUG_DIR, f"debug_{i:04d}.png"), vis)

        if i % 200 == 0:
            print(f"  Frame {i}/{total}")

    cap.release()

    # ======== Pass 3: STFT analysis on each radius ========
    print("\nPass 3/3: STFT analysis ...")

    best_frac = None
    best_peak_score = 0
    all_results = {}

    for frac in RING_FRACS:
        kymo = kymographs[frac]
        f, t_stft, spec = stft_analysis(kymo, fps)
        dom_freq, confidence = extract_dominant_frequency(f, spec, f_min=1.0)

        # Score this radius: mean of (dominant_frequency * confidence)
        # Higher is better — strong signal at a meaningful frequency
        peak_score = np.mean(dom_freq * confidence)
        all_results[frac] = (f, t_stft, spec, dom_freq, confidence)

        print(f"  Radius {frac*100:.0f}%: mean_freq={np.mean(dom_freq):.1f} Hz, "
              f"mean_conf={np.mean(confidence):.3f}, score={peak_score:.3f}")

        if peak_score > best_peak_score:
            best_peak_score = peak_score
            best_frac = frac

    print(f"\n  Best radius: {best_frac * 100:.0f}% of detected radius")

    f, t_stft, spec, dom_freq, confidence = all_results[best_frac]

    # ======== Convert to RPM ========
    # With 2 orange outer dots per revolution:
    #   oscillation_freq = 2 × spin_freq → spin_freq = dom_freq / 2
    # With 1 dominant feature: spin_freq = dom_freq
    rpm_2dots = dom_freq / 2 * 60
    rpm_1dot = dom_freq * 60

    rpm_2dots_s = smooth_1d(rpm_2dots, 5)
    rpm_1dot_s = smooth_1d(rpm_1dot, 5)

    print(f"\n{'=' * 55}")
    print(f"RESULTS (best ring at {best_frac * 100:.0f}% radius)")
    print(f"{'=' * 55}")
    print(f"Dominant frequency range: {dom_freq.min():.1f} - {dom_freq.max():.1f} Hz")
    print(f"RPM (2 dots/rev): {rpm_2dots_s.min():.0f} - {rpm_2dots_s.max():.0f}")
    print(f"RPM (1 dot/rev):  {rpm_1dot_s.min():.0f} - {rpm_1dot_s.max():.0f}")
    print(f"Mean confidence:  {np.mean(confidence):.3f}")

    # ======== Save JSON ========
    results = {
        "video_fps": video_fps,
        "actual_fps": fps,
        "total_frames": total,
        "stft_nperseg": STFT_NPERSEG,
        "best_ring_frac": best_frac,
        "nyquist_hz": fps / 2,
        "max_rpm_2dots": float(fps / 2 / 2 * 60),
        "max_rpm_1dot": float(fps / 2 * 60),
        "time": t_stft.tolist(),
        "dominant_freq_hz": dom_freq.tolist(),
        "confidence": confidence.tolist(),
        "rpm_assuming_2dots": rpm_2dots_s.tolist(),
        "rpm_assuming_1dot": rpm_1dot_s.tolist(),
    }
    with open("angular_velocity.json", "w") as fout:
        json.dump(results, fout, indent=2)
    print("\nSaved angular_velocity.json")

    # ======== Plot ========
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(5, 1, figsize=(14, 18))

    # 1. Kymograph
    kymo_best = kymographs[best_frac]
    axes[0].imshow(kymo_best.T, aspect='auto',
                   extent=[0, total / fps, 360, 0], cmap='hot',
                   interpolation='nearest')
    axes[0].set_ylabel("Angle (°)")
    axes[0].set_title(f"Kymograph — Orange intensity along ring at "
                      f"{best_frac * 100:.0f}% radius")
    axes[0].set_xlabel("Time (s)")

    # 2. Spectrogram
    f_mask = f >= 0.5
    axes[1].pcolormesh(t_stft, f[f_mask], spec[f_mask, :],
                       shading='auto', cmap='viridis')
    axes[1].plot(t_stft, dom_freq, 'r-', lw=1.5, alpha=0.8,
                 label='Dominant frequency')
    axes[1].set_ylabel("Frequency (Hz)")
    axes[1].set_title("Averaged Spectrogram")
    axes[1].set_ylim(0, fps / 2)
    axes[1].legend(loc='upper right')

    # 3. Dominant frequency
    axes[2].plot(t_stft, dom_freq, 'r-', lw=1)
    axes[2].set_ylabel("Dominant Freq (Hz)")
    axes[2].set_title("Dominant Frequency Over Time")
    axes[2].grid(True, alpha=0.3)

    # 4. RPM
    axes[3].plot(t_stft, rpm_2dots_s, 'g-', lw=1.5, label='2 dots/rev')
    axes[3].plot(t_stft, rpm_1dot_s, 'b--', lw=1, alpha=0.6, label='1 dot/rev')
    axes[3].set_ylabel("RPM")
    axes[3].set_title("Estimated RPM")
    axes[3].legend()
    axes[3].grid(True, alpha=0.3)

    # 5. Confidence
    axes[4].plot(t_stft, confidence, 'purple', lw=1)
    axes[4].set_ylabel("Confidence")
    axes[4].set_xlabel("Time (s)")
    axes[4].set_ylim(0, 1)
    axes[4].set_title("STFT Peak Confidence")
    axes[4].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("angular_velocity_plot.png", dpi=150, bbox_inches='tight')
    print("Saved angular_velocity_plot.png")

    # Save kymograph separately
    fig2, ax2 = plt.subplots(figsize=(14, 4))
    ax2.imshow(kymo_best.T, aspect='auto',
               extent=[0, total / fps, 360, 0], cmap='hot',
               interpolation='nearest')
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Angle (°)")
    ax2.set_title("Kymograph")
    plt.tight_layout()
    plt.savefig("kymograph.png", dpi=150, bbox_inches='tight')
    print("Saved kymograph.png")

    plt.show()


if __name__ == "__main__":
    main()
