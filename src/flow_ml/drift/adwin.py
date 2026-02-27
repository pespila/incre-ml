import math


class ADWIN:
    """Adaptive Windowing (ADWIN) for concept drift detection.

    ADWIN maintains a sliding window of variable length and automatically
    detects changes in the mean of the values in the window.
    """

    def __init__(self, delta: float = 0.002) -> None:
        if not (0.0 < delta < 1.0):
            raise ValueError("delta must be in (0, 1)")
        self.delta = float(delta)
        self.window: list[float] = []
        self.width = 0
        self.sum = 0.0
        self.drift_detected = False

    def update(self, value: float) -> bool:
        """Update the window with a new value and check for drift.

        Returns:
            True if drift was detected at this step.
        """
        if not math.isfinite(value):
            raise ValueError("ADWIN requires finite numeric values")
        self.drift_detected = False
        self.window.append(value)
        self.sum += value
        self.width += 1

        min_width = 2
        if self.width < min_width:
            return False

        while self.width >= min_width:
            # Check for significant difference in means across all possible splits
            # Efficient version: check every split
            # In a production-grade ADWIN, we'd use a bucket-based approach
            # but for clarity and correctness in this mission, we use the window logic.
            found_split = False

            # Sub-window sums
            w1_sum = 0.0
            w1_width = 0

            for i in range(1, self.width):
                w1_width += 1
                w1_sum += self.window[i - 1]

                w2_width = self.width - w1_width
                w2_sum = self.sum - w1_sum

                m1 = w1_sum / w1_width
                m2 = w2_sum / w2_width

                # Epsilon calculation based on Hoeffding bound
                # m = harmonic mean of widths
                m = 1.0 / (1.0 / w1_width + 1.0 / w2_width)
                delta_p = max(self.delta / self.width, 1e-300)
                epsilon = math.sqrt(max(0.0, (1.0 / (2 * m)) * math.log(2.0 / delta_p)))

                if abs(m1 - m2) > epsilon:
                    found_split = True
                    break

            if found_split:
                self.drift_detected = True
                # Remove the oldest element and update stats
                removed = self.window.pop(0)
                self.sum -= removed
                self.width -= 1
            else:
                break

        return self.drift_detected

    def clear(self) -> None:
        """Reset ADWIN state."""
        self.window = []
        self.width = 0
        self.sum = 0.0
        self.drift_detected = False
