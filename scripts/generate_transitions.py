"""Generate reproducible simulated RL transitions for CropAI.

The supplied CSV is used as a seed for realistic environmental ranges. The
crop interactions and rewards are explicit simulator assumptions stored in
configs/crop_parameters.json. This file is an auditable training-transition
sample; the PPO agent will later generate additional transitions online.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "Smart_Farming_Crop_Yield.csv"
DEFAULT_CONFIG = ROOT / "configs" / "crop_parameters.json"
DEFAULT_OUTPUT = ROOT / "data" / "generated" / "cropai_rl_transitions_100k.csv"
DEFAULT_SUMMARY = ROOT / "data" / "generated" / "generation_summary.json"

CROPS = ("maize", "beans", "pumpkin")
LAYOUTS = ("alternating_rows", "paired_rows", "three_sisters_clusters", "pumpkin_border")
SPACING_LEVELS = ("compact", "recommended", "wide")
SOIL_TYPES = ("sandy", "loam", "clay")
SEASON_WEEKS = 16


def clamp(value: float, low: float, high: float) -> float:
    return float(max(low, min(high, value)))


def suitability(value: float, optimal: list[float], tolerable: list[float]) -> float:
    opt_low, opt_high = optimal
    tol_low, tol_high = tolerable
    if opt_low <= value <= opt_high:
        return 1.0
    if value < tol_low or value > tol_high:
        return 0.1
    if value < opt_low:
        return clamp((value - tol_low) / max(opt_low - tol_low, 1e-6), 0.1, 1.0)
    return clamp((tol_high - value) / max(tol_high - opt_high, 1e-6), 0.1, 1.0)


def spacing_score(level: str) -> float:
    return {"compact": 0.88, "recommended": 1.0, "wide": 0.92}[level]


def make_weekly_rainfall(
    rng: np.random.Generator, seasonal_rainfall: float, delay_days: int
) -> np.ndarray:
    onset_week = min(SEASON_WEEKS - 1, delay_days // 7)
    active_weeks = SEASON_WEEKS - onset_week
    weights = rng.gamma(shape=1.35, scale=1.0, size=active_weeks)
    dry_mask = rng.random(active_weeks) < rng.uniform(0.12, 0.30)
    weights[dry_mask] *= rng.uniform(0.0, 0.12)
    if weights.sum() <= 0:
        weights[:] = 1
    rainfall = np.zeros(SEASON_WEEKS)
    rainfall[onset_week:] = seasonal_rainfall * weights / weights.sum()
    return rainfall


def choose_crop_set(rng: np.random.Generator) -> tuple[str, ...]:
    options = (
        ("maize",),
        ("beans",),
        ("pumpkin",),
        ("maize", "beans"),
        ("maize", "pumpkin"),
        ("beans", "pumpkin"),
        ("maize", "beans", "pumpkin"),
    )
    probabilities = (0.04, 0.03, 0.03, 0.18, 0.12, 0.10, 0.50)
    return options[int(rng.choice(len(options), p=probabilities))]


def planned_planting_weeks(
    rng: np.random.Generator, crops: tuple[str, ...], rainfall_delay_days: int
) -> dict[str, int]:
    onset = min(4, rainfall_delay_days // 7)
    plans: dict[str, int] = {}
    offsets = {"maize": 0, "beans": 1, "pumpkin": 2}
    for crop in crops:
        jitter = int(rng.integers(-1, 2))
        plans[crop] = int(clamp(onset + offsets[crop] + jitter, 0, 6))
    return plans


def crop_land_shares(crops: tuple[str, ...], layout: str) -> dict[str, float]:
    if len(crops) == 1:
        return {crops[0]: 1.0}
    if set(crops) == set(CROPS):
        if layout == "pumpkin_border":
            return {"maize": 0.48, "beans": 0.34, "pumpkin": 0.18}
        return {"maize": 0.44, "beans": 0.31, "pumpkin": 0.25}
    return {crop: 1.0 / len(crops) for crop in crops}


def terminal_yields(
    *,
    crops: tuple[str, ...],
    planted: dict[str, int | None],
    water_stress: dict[str, list[float]],
    temperature: float,
    fertility: float,
    soil_factor: float,
    layout: str,
    spacing: str,
    config: dict,
    rng: np.random.Generator,
) -> tuple[dict[str, float], float, float]:
    shares = crop_land_shares(crops, layout)
    layout_cfg = config["layouts"][layout]
    yields: dict[str, float] = {crop: 0.0 for crop in CROPS}
    partial_ler_values: list[float] = []

    for crop in crops:
        if planted[crop] is None:
            continue
        cfg = config["crops"][crop]
        temp_factor = suitability(
            temperature, cfg["optimal_temperature_c"], cfg["tolerable_temperature_c"]
        )
        mean_stress = float(np.mean(water_stress[crop])) if water_stress[crop] else 1.0
        water_factor = clamp(1.0 - mean_stress * cfg["water_sensitivity"], 0.12, 1.05)
        interaction = 1.0
        if len(crops) > 1:
            interaction *= layout_cfg["competition_factor"]
        if "beans" in crops and crop == "maize":
            interaction += config["crops"]["beans"]["nitrogen_fixation_bonus"]
        if "pumpkin" in crops:
            interaction += config["crops"]["pumpkin"]["soil_cover_moisture_bonus"] * 0.5
        planting_delay = max(0, planted[crop] - 2)
        timing_factor = max(0.72, 1.0 - 0.055 * planting_delay)
        noise = rng.normal(1.0, 0.055)
        environmental_monocrop_yield = (
            cfg["base_monocrop_yield_kg_ha"]
            * temp_factor
            * water_factor
            * fertility
            * soil_factor
            * spacing_score(spacing)
            * timing_factor
            * noise
        )
        crop_yield = environmental_monocrop_yield * shares[crop] * interaction
        yields[crop] = max(0.0, crop_yield)
        if environmental_monocrop_yield > 0:
            partial_ler_values.append(yields[crop] / environmental_monocrop_yield)

    total = sum(yields.values())
    return yields, total, sum(partial_ler_values)


def generate(args: argparse.Namespace) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(args.seed)
    source = pd.read_csv(args.input)
    with open(args.config, "r", encoding="utf-8") as handle:
        config = json.load(handle)

    required = {
        "soil_moisture_%",
        "soil_pH",
        "temperature_C",
        "rainfall_mm",
        "humidity_%",
        "sunlight_hours",
    }
    missing = required.difference(source.columns)
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {sorted(missing)}")

    episodes = math.ceil(args.transitions / SEASON_WEEKS)
    records: list[dict] = []

    for episode_id in range(1, episodes + 1):
        seed_row = source.iloc[int(rng.integers(0, len(source)))]
        soil_type = str(rng.choice(SOIL_TYPES, p=(0.29, 0.46, 0.25)))
        soil_cfg = config["soils"][soil_type]
        crops = choose_crop_set(rng)
        layout = str(rng.choice(LAYOUTS))
        spacing = str(rng.choice(SPACING_LEVELS, p=(0.30, 0.48, 0.22)))
        farm_size_acres = float(rng.uniform(0.5, 5.0))
        rainfall_delay_days = int(rng.integers(0, 29))

        source_rainfall = float(seed_row["rainfall_mm"])
        seasonal_rainfall = clamp(
            source_rainfall * rng.uniform(1.45, 2.75) + rng.normal(0, 28), 200, 800
        )
        temperature = clamp(float(seed_row["temperature_C"]) + rng.normal(0, 2.0), 18, 35)
        humidity = clamp(float(seed_row["humidity_%"]) + rng.normal(0, 5.0), 35, 92)
        sunlight = clamp(float(seed_row["sunlight_hours"]) + rng.normal(0, 0.8), 3.5, 11)
        soil_ph = clamp(float(seed_row["soil_pH"]) + rng.normal(0, 0.18), 5.2, 7.8)
        fertility = clamp(
            rng.normal(soil_cfg["fertility_factor"], 0.10) * suitability(
                soil_ph, [5.8, 7.0], [5.0, 8.0]
            ),
            0.55,
            1.15,
        )
        soil_moisture = clamp(
            float(seed_row["soil_moisture_%"]) * soil_cfg["water_holding_factor"],
            8,
            48,
        )
        weekly_rainfall = make_weekly_rainfall(rng, seasonal_rainfall, rainfall_delay_days)
        plans = planned_planting_weeks(rng, crops, rainfall_delay_days)
        planted: dict[str, int | None] = {crop: None for crop in CROPS}
        water_stress: dict[str, list[float]] = {crop: [] for crop in CROPS}
        cumulative_rainfall = 0.0
        consecutive_dry_weeks = 0

        for week in range(SEASON_WEEKS):
            rain = float(weekly_rainfall[week])
            cumulative_rainfall += rain
            consecutive_dry_weeks = consecutive_dry_weeks + 1 if rain < 8 else 0
            previous_moisture = soil_moisture
            # Simplified weekly bucket model. Rainfall millimetres are converted
            # into percentage-point soil moisture gains; evapotranspiration is
            # deliberately bounded so a normal wet season does not collapse to
            # permanent drought after only a few weeks.
            evaporation = max(1.2, 1.4 + 0.08 * (temperature - 20) + 0.08 * sunlight)
            infiltration = rain * 0.20 * soil_cfg["water_holding_factor"]
            drainage = max(0.0, soil_moisture + infiltration - 46) * soil_cfg["drainage_factor"]
            soil_moisture = clamp(soil_moisture + infiltration - evaporation - drainage, 3, 50)

            action_crop = "wait"
            for crop in CROPS:
                if crop in plans and plans[crop] == week and planted[crop] is None:
                    action_crop = crop
                    planted[crop] = week
                    break

            active_crops = [
                crop for crop in CROPS
                if planted[crop] is not None and week >= int(planted[crop])
            ]
            stress_values = []
            for crop in active_crops:
                age = week - int(planted[crop])
                cfg = config["crops"][crop]
                target_moisture = 23 + 4 * cfg["water_sensitivity"]
                stress = clamp((target_moisture - soil_moisture) / target_moisture, 0, 1)
                if age in cfg["critical_stage_weeks"]:
                    stress = clamp(stress * 1.25, 0, 1)
                water_stress[crop].append(stress)
                stress_values.append(stress)

            mean_stress = float(np.mean(stress_values)) if stress_values else 0.0
            invalid_action = int(action_crop != "wait" and action_crop not in crops)
            diversity = len(active_crops) / 3
            growth_reward = (
                0.55 * diversity
                + 0.025 * rain
                + 0.04 * soil_moisture
                - 1.8 * mean_stress
                - 0.5 * consecutive_dry_weeks
                - 2.0 * invalid_action
            )

            done = week == SEASON_WEEKS - 1
            yields = {crop: 0.0 for crop in CROPS}
            total_yield = 0.0
            ler = 0.0
            failure_risk = clamp(
                0.12
                + 0.42 * mean_stress
                + 0.025 * consecutive_dry_weeks
                + 0.10 * int(seasonal_rainfall < 300),
                0.02,
                0.95,
            )
            terminal_bonus = 0.0

            if done:
                yields, total_yield, ler = terminal_yields(
                    crops=crops,
                    planted=planted,
                    water_stress=water_stress,
                    temperature=temperature,
                    fertility=fertility,
                    soil_factor=soil_cfg["fertility_factor"],
                    layout=layout,
                    spacing=spacing,
                    config=config,
                    rng=rng,
                )
                season_stress = np.mean(
                    [value for values in water_stress.values() for value in values] or [0.0]
                )
                failure_risk = clamp(
                    0.05
                    + 0.68 * float(season_stress)
                    + 0.12 * int(any(planted[crop] is None for crop in crops))
                    + 0.08 * int(seasonal_rainfall < 300),
                    0.02,
                    0.97,
                )
                normalized_yield = sum(
                    yields[crop] / config["crops"][crop]["base_monocrop_yield_kg_ha"]
                    for crop in crops
                )
                terminal_bonus = 18 * normalized_yield + 8 * ler - 18 * failure_risk

            reward = growth_reward + terminal_bonus
            next_rain = float(weekly_rainfall[week + 1]) if not done else 0.0
            next_moisture = clamp(
                soil_moisture
                + next_rain * 0.20 * soil_cfg["water_holding_factor"]
                - evaporation,
                3,
                50,
            ) if not done else soil_moisture

            row = {
                "episode_id": episode_id,
                "source_farm_id": seed_row["farm_id"],
                "week": week + 1,
                "farm_size_acres": round(farm_size_acres, 3),
                "soil_type": soil_type,
                "soil_ph": round(soil_ph, 3),
                "soil_fertility_score": round(fertility, 4),
                "temperature_c": round(temperature, 3),
                "humidity_percent": round(humidity, 3),
                "sunlight_hours": round(sunlight, 3),
                "seasonal_rainfall_mm": round(seasonal_rainfall, 3),
                "rainfall_delay_days": rainfall_delay_days,
                "weekly_rainfall_mm": round(rain, 3),
                "cumulative_rainfall_mm": round(cumulative_rainfall, 3),
                "consecutive_dry_weeks": consecutive_dry_weeks,
                "soil_moisture_percent": round(previous_moisture, 3),
                "crop_combination": "+".join(crops),
                "layout_type": layout,
                "spacing_level": spacing,
                "maize_planted": int(planted["maize"] is not None),
                "beans_planted": int(planted["beans"] is not None),
                "pumpkin_planted": int(planted["pumpkin"] is not None),
                "maize_age_weeks": max(0, week - planted["maize"]) if planted["maize"] is not None else 0,
                "beans_age_weeks": max(0, week - planted["beans"]) if planted["beans"] is not None else 0,
                "pumpkin_age_weeks": max(0, week - planted["pumpkin"]) if planted["pumpkin"] is not None else 0,
                "action_crop": action_crop,
                "action_layout": layout if week == 0 else "keep",
                "action_spacing": spacing if week == 0 else "keep",
                "mean_water_stress": round(mean_stress, 4),
                "next_week_rainfall_mm": round(next_rain, 3),
                "next_soil_moisture_percent": round(next_moisture, 3),
                "maize_yield_kg_ha": round(yields["maize"], 3),
                "beans_yield_kg_ha": round(yields["beans"], 3),
                "pumpkin_yield_kg_ha": round(yields["pumpkin"], 3),
                "total_yield_kg_ha": round(total_yield, 3),
                "land_equivalent_ratio": round(ler, 4),
                "failure_risk": round(failure_risk, 4),
                "risk_level": "low" if failure_risk < 0.30 else ("medium" if failure_risk < 0.60 else "high"),
                "reward": round(reward, 5),
                "done": int(done),
            }
            records.append(row)

            if len(records) >= args.transitions:
                break
        if len(records) >= args.transitions:
            break

    frame = pd.DataFrame.from_records(records)
    summary = {
        "seed": args.seed,
        "source_rows": int(len(source)),
        "generated_transitions": int(len(frame)),
        "episodes": int(frame["episode_id"].nunique()),
        "season_weeks": SEASON_WEEKS,
        "columns": int(len(frame.columns)),
        "terminal_transitions": int(frame["done"].sum()),
        "crop_combination_counts": frame.loc[frame["done"] == 1, "crop_combination"]
        .value_counts()
        .to_dict(),
        "risk_level_counts_terminal": frame.loc[frame["done"] == 1, "risk_level"]
        .value_counts()
        .to_dict(),
        "mean_terminal_total_yield_kg_ha": round(
            float(frame.loc[frame["done"] == 1, "total_yield_kg_ha"].mean()), 3
        ),
        "mean_terminal_ler": round(
            float(frame.loc[frame["done"] == 1, "land_equivalent_ratio"].mean()), 4
        ),
        "notes": [
            "The supplied CSV seeds environmental distributions.",
            "Crop interaction and yield equations are transparent simulator assumptions.",
            "PPO will generate additional online transitions during training.",
        ],
    }
    return frame, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--transitions", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame, summary = generate(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    with open(args.summary, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))
    print(f"Saved transitions to: {args.output}")


if __name__ == "__main__":
    main()
