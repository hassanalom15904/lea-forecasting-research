"""Lea's cycle predictor and its evaluation on synthetic data.

DynamicCyclePredictor is the forecasting model. Running this file evaluates it
on simulated cycle histories; no real health data is used.

    python lea_research.py            # full evaluation
    python lea_research.py --example  # one worked example for a single user
"""

from __future__ import annotations

import json
import math
import random
import sys
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from statistics import mean, stdev


@dataclass
class CycleState:
    # The small amount of information we keep for each user
    mean_days: float = 28.0  # Our best guess of their usual cycle length
    variance: float = 16.0  # How unsure we are about that guess
    last_period_start: date | None = None
    completed_cycles: int = 0
    unusual_cycles_in_a_row: int = 0


@dataclass(frozen=True)
class CycleUpdate:
    # What changed after someone logged a period
    observed_cycle_days: int | None
    new_average_days: float
    was_unusual: bool


@dataclass(frozen=True)
class CyclePrediction:
    # The next estimated period date and its possible date range
    predicted_start: date
    earliest_start: date
    latest_start: date
    mean_cycle_days: float
    uncertainty_days: float


class DynamicCyclePredictor:
    # Updates a person's cycle estimate whenever they finish a new cycle
    def __init__(
        self,
        q: float = 1.0,
        r: float = 4.0,
        initial_mean: float = 28.0,
        initial_variance: float = 16.0,
    ) -> None:
        # Start with a 28-day average and a fairly wide uncertainty
        # q is how much the usual cycle length might shift over time
        # r is how much an individual cycle might differ from that usual length
        if q < 0 or r <= 0 or initial_variance <= 0:
            raise ValueError("q must be non-negative and r/variance must be positive.")
        if not all(math.isfinite(v) for v in (q, r, initial_mean, initial_variance)):
            raise ValueError("Model settings must be real, finite numbers.")

        self.q = q
        self.r = r
        self.initial_mean = initial_mean
        self.initial_variance = initial_variance
        self.users: dict[str, CycleState] = {}

    def _get_state(self, user_id: str) -> CycleState:
        # Find the person's saved numbers or give a new user a starting point
        if not user_id.strip():
            raise ValueError("A user ID is required.")

        if user_id not in self.users:
            self.users[user_id] = CycleState(
                mean_days=self.initial_mean,
                variance=self.initial_variance,
            )
        return self.users[user_id]

    def record_period(self, user_id: str, start_date: date) -> CycleUpdate:
        # Use a new period start date to learn from the last completed cycle
        state = self._get_state(user_id)

        # The first period gives us a starting date, but not a full cycle length
        if state.last_period_start is None:
            state.last_period_start = start_date
            return CycleUpdate(None, state.mean_days, False)

        if start_date <= state.last_period_start:
            raise ValueError("The new period date must be after the previous one.")

        # A cycle length is the number of days between two period start dates
        cycle_days = (start_date - state.last_period_start).days

        # Flag gaps outside the supported range for review
        if not 15 <= cycle_days <= 60:
            raise ValueError(
                f"A {cycle_days}-day gap needs checking. "
                "There might be a missing log or an unusual cycle."
            )

        # Step 1: Allow the usual cycle length to have changed a little
        predicted_mean = state.mean_days
        predicted_variance = state.variance + self.q

        # Step 2: Compare the new cycle with what we expected
        difference = cycle_days - predicted_mean
        total_variance = predicted_variance + self.r
        z_score = abs(difference) / math.sqrt(total_variance)

        # Downweight observations more than three standard deviations away
        unusual = z_score > 3.0
        state.unusual_cycles_in_a_row = (
            state.unusual_cycles_in_a_row + 1 if unusual else 0
        )
        observation_variance = self.r * 9 if unusual else self.r

        # Several unusual cycles in a row may mean their baseline has changed
        # In that case, let the model adapt faster for this update only
        if state.unusual_cycles_in_a_row >= 3:
            predicted_variance = state.variance + self.q * 4

        # Step 3: Work out how much to trust the new cycle (Kalman gain)
        total_variance = predicted_variance + observation_variance
        gain = predicted_variance / total_variance

        # Step 4: Move the average towards the latest cycle length
        state.mean_days = predicted_mean + gain * difference

        # Step 5: Update how certain we are about the new average
        state.variance = (1 - gain) * predicted_variance
        state.last_period_start = start_date
        state.completed_cycles += 1

        return CycleUpdate(cycle_days, state.mean_days, unusual)

    def predict_next_period(self, user_id: str) -> CyclePrediction:
        """Estimate the next period date using the latest saved cycle pattern."""
        state = self._get_state(user_id)
        if state.last_period_start is None:
            raise ValueError("Log at least one period start date first.")

        # The next cycle uses our latest average as its best guess
        predicted_length = state.mean_days

        # We include uncertainty in the estimate, future drift and cycle noise
        next_variance = state.variance + self.q + self.r
        standard_deviation = math.sqrt(next_variance)

        # Use a nominal 95% prediction interval
        margin = 1.96 * standard_deviation
        start = state.last_period_start

        return CyclePrediction(
            predicted_start=start + timedelta(days=round(predicted_length)),
            earliest_start=start + timedelta(days=round(predicted_length - margin)),
            latest_start=start + timedelta(days=round(predicted_length + margin)),
            mean_cycle_days=predicted_length,
            uncertainty_days=standard_deviation,
        )

    def save(self, path: Path) -> None:
        """Save the latest estimates so they are not lost when the app restarts."""
        # JSON is enough for a local example. When integrating with Lea use its database
        data = {
            "settings": {
                "q": self.q,
                "r": self.r,
                "initial_mean": self.initial_mean,
                "initial_variance": self.initial_variance,
            },
            "users": {},
        }
        for user_id, state in self.users.items():
            saved = asdict(state)
            saved["last_period_start"] = (
                state.last_period_start.isoformat() if state.last_period_start else None
            )
            data["users"][user_id] = saved

        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_name(path.name + ".tmp")
        temp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        temp_path.replace(path)

    @classmethod
    def load(cls, path: Path) -> DynamicCyclePredictor:
        """Read previously saved estimates and continue learning from them."""
        raw = json.loads(path.read_text(encoding="utf-8"))
        model = cls(**raw["settings"])

        for user_id, saved in raw["users"].items():
            if saved["last_period_start"] is not None:
                saved["last_period_start"] = date.fromisoformat(
                    saved["last_period_start"]
                )
            model.users[user_id] = CycleState(**saved)

        return model


def run_predictor_example():
    # Example to show how the prediction changes with new data
    # Synthetic dates used here for illustration
    model = DynamicCyclePredictor(q=1.0, r=4.0)

    model.record_period("example_user", date(2026, 1, 1))
    print("First prediction:", model.predict_next_period("example_user"))

    first_update = model.record_period("example_user", date(2026, 1, 31))
    print("After a 30-day cycle:", first_update)

    second_update = model.record_period("example_user", date(2026, 3, 4))
    print("After a 32-day cycle:", second_update)
    print("Updated prediction:", model.predict_next_period("example_user"))

    # Save and load the model to show the updates can carry over
    # Calling this example writes a local JSON file
    example_path = Path("cycle_prediction_example.json")
    model.save(example_path)
    restored_model = DynamicCyclePredictor.load(example_path)
    print(
        "Prediction after reopening:",
        restored_model.predict_next_period("example_user"),
    )


# Everything below evaluates the predictor on simulated cycle histories
# The data are synthetic, so this is not a clinical validation

# Settings used for the results in the report
EVALUATION_SEED = 20261124
CALIBRATION_SEED = 73109
N_HISTORIES = 20_000
CYCLES_PER_HISTORY = 12
N_CALIBRATION = 5_000
TARGET_COVERAGE = 0.95
FIXED_RULE_DAYS = 28


@dataclass(frozen=True)
class ForecastResult:
    # How one forecast compared with the cycle that actually happened, in days
    model_error: int  # How far off our predicted start date was
    fixed_error: int  # How far off a fixed 28-day guess was
    running_error: int  # How far off the running average was
    distance_outside: int  # How far outside our date range it landed (0 if inside)
    interval_dates: int  # How many dates our range covered, counting both ends


@dataclass(frozen=True)
class SyntheticHistory:
    # One simulated person and how our forecasts did for them
    noise_sd: float
    lengths: list[int]
    forecasts: list[ForecastResult]


def generate_history(rng: random.Random, cycles: int) -> tuple[float, list[int]]:
    # Each person gets their own amount of cycle-to-cycle noise
    noise_sd = rng.uniform(0.75, 4.5)

    # Their usual length starts near 28 days and drifts slowly over time
    usual_length = min(36, max(21, rng.gauss(28, 3)))
    lengths = []
    for _ in range(cycles):
        usual_length = min(40, max(20, usual_length + rng.gauss(0, math.sqrt(0.5))))
        days = round(rng.gauss(usual_length, noise_sd))

        # Redraw any cycle outside the range the predictor accepts
        while not 15 <= days <= 60:
            days = round(rng.gauss(usual_length, noise_sd))
        lengths.append(days)
    return noise_sd, lengths


def evaluate_history(lengths: list[int]) -> list[ForecastResult]:
    # Forecast each cycle before we see it, then record it and move on
    model = DynamicCyclePredictor()
    start = date(2026, 1, 1)
    model.record_period("user", start)
    results = []
    for i, days in enumerate(lengths):
        prediction = model.predict_next_period("user")
        actual = start + timedelta(days=days)

        # The running average only uses cycles we have already seen
        running_mean = round(mean(lengths[:i])) if i else FIXED_RULE_DAYS

        # Zero means the actual start date was inside our range
        distance_outside = max(
            (prediction.earliest_start - actual).days,
            (actual - prediction.latest_start).days,
            0,
        )
        interval_dates = (prediction.latest_start - prediction.earliest_start).days + 1

        results.append(
            ForecastResult(
                model_error=abs((prediction.predicted_start - actual).days),
                fixed_error=abs(FIXED_RULE_DAYS - days),
                running_error=abs(running_mean - days),
                distance_outside=distance_outside,
                interval_dates=interval_dates,
            )
        )
        model.record_period("user", actual)
        start = actual
    return results


def fit_padding() -> int:
    # Use a separate set of histories to decide how much to widen our ranges
    # Each history gives one forecast at a random point in its timeline
    rng = random.Random(CALIBRATION_SEED)
    distances = []
    for _ in range(N_CALIBRATION):
        _, lengths = generate_history(rng, rng.randint(1, CYCLES_PER_HISTORY))
        distances.append(evaluate_history(lengths)[-1].distance_outside)

    # Split-conformal rule: the finite-sample adjusted 95% quantile of these distances
    rank = math.ceil((N_CALIBRATION + 1) * TARGET_COVERAGE)
    return sorted(distances)[rank - 1]


def summarize(label: str, histories: list[SyntheticHistory], padding: int) -> None:
    # Print accuracy and coverage for one group of people
    results = [r for h in histories for r in h.forecasts]
    model_mae = mean(r.model_error for r in results)
    fixed_mae = mean(r.fixed_error for r in results)
    running_mae = mean(r.running_error for r in results)
    coverage = mean(r.distance_outside == 0 for r in results)
    padded = mean(r.distance_outside <= padding for r in results)

    # Forecasts for the same person are linked, so we measure uncertainty
    # across people rather than across individual forecasts
    person_coverage = [
        mean(r.distance_outside == 0 for r in h.forecasts) for h in histories
    ]
    coverage_se = stdev(person_coverage) / math.sqrt(len(histories))
    gains = [
        mean(r.running_error - r.model_error for r in h.forecasts) for h in histories
    ]
    gain = mean(gains)
    gain_se = stdev(gains) / math.sqrt(len(histories))

    coverage_low = max(0, coverage - 1.96 * coverage_se)
    coverage_high = min(1, coverage + 1.96 * coverage_se)
    print(
        f"{label:7} {len(results):6} {model_mae:.4f} {fixed_mae:.4f} "
        f"{running_mae:.4f} {coverage:.2%} {padded:.2%}"
    )
    print(
        f"  MC coverage CI: {coverage_low:.2%} to {coverage_high:.2%}; "
        f"paired gain CI: {gain - 1.96 * gain_se:.4f} to {gain + 1.96 * gain_se:.4f}"
    )


def main() -> None:
    # Run the full evaluation and print the results used in the report
    padding = fit_padding()
    rng = random.Random(EVALUATION_SEED)
    histories = []
    for _ in range(N_HISTORIES):
        noise_sd, lengths = generate_history(rng, CYCLES_PER_HISTORY)
        histories.append(SyntheticHistory(noise_sd, lengths, evaluate_history(lengths)))

    # Sort by noise so we can split people into five equal groups later
    histories.sort(key=lambda h: h.noise_sd)
    assert sum(len(h.forecasts) for h in histories) == N_HISTORIES * CYCLES_PER_HISTORY

    width = mean(r.interval_dates for h in histories for r in h.forecasts)
    padded_width = width + 2 * padding
    print(f"Padding: {padding} days each side")
    print(f"Mean interval length: {width:.2f} dates ({padded_width:.2f} after padding)")
    print("Group   N      Model  Fixed28 Running Coverage Padded")
    summarize("Overall", histories, padding)

    # Quintiles of the true (simulated) noise level
    size = len(histories) // 5
    for i in range(5):
        summarize(f"Q{i + 1}", histories[i * size : (i + 1) * size], padding)

    # In practice we cannot see the true noise level, so we group people by how
    # variable their first six cycles were and check forecasts 7 to 12
    for label, high in [("SD < 3", False), ("SD >= 3", True)]:
        group = [
            h.forecasts[6:] for h in histories if (stdev(h.lengths[:6]) >= 3) == high
        ]
        later = [r for forecasts in group for r in forecasts]
        print(
            f"{label}: {len(group)} users; later coverage "
            f"{mean(r.distance_outside == 0 for r in later):.2%}; padded "
            f"{mean(r.distance_outside <= padding for r in later):.2%}"
        )


if __name__ == "__main__":
    if "--example" in sys.argv[1:]:
        run_predictor_example()
    else:
        main()
