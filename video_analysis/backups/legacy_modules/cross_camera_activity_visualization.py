
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from cross_camera_temporal_activity import (
    extract_activity,
    calculate_correlation,
    SAMPLE_INTERVAL,
    MAX_LAG_SECONDS,
    MIN_COMPARISON_SAMPLES
)


def align_activity(first, second, lag):

    if lag > 0:
        a = first[:-lag]
        b = second[lag:]

    elif lag < 0:
        a = first[-lag:]
        b = second[:lag]

    else:
        a = first
        b = second

    length = min(len(a), len(b))

    return a[:length], b[:length]


def main():

    print("=" * 55)
    print("TRUSTVAULT CROSS-CAMERA ACTIVITY VISUALIZATION")
    print("=" * 55)

    video1_path = input(
        "Enter first video path: "
    ).strip().strip('"')

    video2_path = input(
        "Enter second video path: "
    ).strip().strip('"')

    try:
        start1 = float(
            input("Enter first video starting timestamp: ")
        )

        start2 = float(
            input("Enter second video starting timestamp: ")
        )

    except ValueError:
        print("ERROR: Enter valid timestamps.")
        return

    print("\nExtracting Camera 1 activity...")

    result1 = extract_activity(video1_path, start1)

    if result1 is None:
        return

    print("Extracting Camera 2 activity...")

    result2 = extract_activity(video2_path, start2)

    if result2 is None:
        return

    activity1 = result1["activity"]
    activity2 = result2["activity"]

    if (
        len(activity1) < MIN_COMPARISON_SAMPLES
        or len(activity2) < MIN_COMPARISON_SAMPLES
    ):
        print("ERROR: Not enough activity samples.")
        return

    max_lag = int(
        MAX_LAG_SECONDS / SAMPLE_INTERVAL
    )

    results = []

    for lag in range(-max_lag, max_lag + 1):

        correlation = calculate_correlation(
            activity1,
            activity2,
            lag
        )

        if correlation is not None:
            results.append((lag, correlation))

    if not results:
        print("No valid correlation found.")
        return

    results.sort(
        key=lambda item: item[1],
        reverse=True
    )

    best_lag, best_correlation = results[0]

    aligned1, aligned2 = align_activity(
        activity1,
        activity2,
        best_lag
    )

    if len(aligned1) < MIN_COMPARISON_SAMPLES:
        print("ERROR: Insufficient aligned samples.")
        return

    # Original activity timelines

    time1 = np.arange(len(activity1)) * SAMPLE_INTERVAL
    time2 = np.arange(len(activity2)) * SAMPLE_INTERVAL

    # Matched sample timeline

    aligned_time = (
        np.arange(len(aligned1)) * SAMPLE_INTERVAL
    )

    # Create visualization

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(12, 9)
    )

    fig.suptitle(
        "TRUSTVAULT - Cross-Camera Activity Analysis",
        fontsize=15
    )

    # Graph 1: Original activity

    axes[0].plot(
        time1,
        activity1,
        label="Camera 1",
        linewidth=1.5
    )

    axes[0].plot(
        time2,
        activity2,
        label="Camera 2",
        linewidth=1.5
    )

    axes[0].set_title(
        "Activity Before Time Alignment"
    )

    axes[0].set_xlabel(
        "Elapsed time from selected starting point (seconds)"
    )

    axes[0].set_ylabel(
        "Visual activity score"
    )

    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Graph 2: Aligned activity

    axes[1].plot(
        aligned_time,
        aligned1,
        label="Camera 1 - aligned",
        linewidth=1.5
    )

    axes[1].plot(
        aligned_time,
        aligned2,
        label="Camera 2 - aligned",
        linewidth=1.5
    )

    axes[1].set_title(
        "Activity After Estimated Time Alignment"
    )

    axes[1].set_xlabel(
        "Matched comparison time (seconds)"
    )

    axes[1].set_ylabel(
        "Visual activity score"
    )

    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.figtext(
        0.5,
        0.01,
        f"Estimated offset: {best_lag * SAMPLE_INTERVAL:+.2f} s"
        f" | Correlation: {best_correlation:.4f}",
        ha="center",
        fontsize=11
    )

    plt.tight_layout(rect=[0, 0.04, 1, 0.95])

    output_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "cross_camera_activity_comparison.png"
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    print("\n========== VISUALIZATION RESULTS ==========")

    print(
        "Best relative offset:",
        f"{best_lag * SAMPLE_INTERVAL:+.2f} seconds"
    )

    print(
        "Correlation:",
        f"{best_correlation:.4f}"
    )

    print(
        "Aligned samples:",
        len(aligned1)
    )

    print("\nVisualization saved:")
    print(output_path)

    print("\nNOTE:")
    print("The graph compares visual activity patterns.")
    print("Similar patterns do not prove the same event.")
    print("Different camera angles can affect activity scores.")
    print("The estimated offset is not confirmed synchronization.")
    print("Results are experimental, not proof of authenticity.")

    print("=" * 55)

    plt.show()


if __name__ == "__main__":
    main()

