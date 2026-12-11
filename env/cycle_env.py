import gym
from gym import spaces
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import re


class CycleSyncedMealPlanEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, csv_path='../data/cleaned/foods_sample.csv', phase: str = "luteal", days: int = 7, meals_per_day: int = 3, items_per_meal: int = 2, render_mode=None):
        super().__init__()
        self.food_df = pd.read_csv(csv_path).reset_index(drop=True)
        self.phase = phase
        self.days = days
        self.meals_per_day = meals_per_day
        self.items_per_meal = items_per_meal
        self.render_mode = render_mode

        # baseline is 1 item per meal, 3 meals per day, for 7 days is 21 steps
        # to make it easy to expand later to multiple items per meal
        self.steps_per_day = self.meals_per_day * self.items_per_meal
        self.max_steps = self.days * self.steps_per_day
        self.num_foods = len(self.food_df)
        self.food_names = self.food_df["item_name"].tolist()

        self.target_cols = [
            "protein", "complex_carbs", "fiber", "calcium", "iron",
            "magnesium", "potassium", "zinc", "vitamin_d", "vitamin_b6", "omega3"
        ]
        self.limit_cols = ["sugars", "saturated_fat", "sodium", "calories"]
        self.food_targets = self.food_df[self.target_cols].to_numpy(dtype=np.float32)
        self.food_limits = self.food_df[self.limit_cols].to_numpy(dtype=np.float32)
        self.nutrient_meta = {
            # target nutrients
            "protein":       {"weight": 1.0, "unit": "g"},
            "complex_carbs": {"weight": 1.3, "unit": "g"},
            "fiber":         {"weight": 1.3, "unit": "g"},
            "calcium":       {"weight": 1.0, "unit": "mg"},
            "iron":          {"weight": 1.3, "unit": "mg"},
            "magnesium":     {"weight": 1.5, "unit": "mg"},
            "potassium":     {"weight": 1.5, "unit": "mg"},
            "zinc":          {"weight": 0.8, "unit": "mg"},
            "vitamin_d":     {"weight": 1.8, "unit": "µg"},
            "vitamin_b6":    {"weight": 1.5, "unit": "mg"},
            "omega3":        {"weight": 1.8, "unit": "g"},
            # nutrients to limit
            "sugars":        {"weight": 1.5, "unit": "g"},
            "saturated_fat": {"weight": 1.2, "unit": "g"},
            "sodium":        {"weight": 2.6, "unit": "mg"},
            "calories":      {"weight": 1.0, "unit": "kcal"},
        }
        self.target_weights = np.array(
            [self.nutrient_meta[c]["weight"] for c in self.target_cols], dtype=np.float32
        )
        self.limit_weights = np.array(
            [self.nutrient_meta[c]["weight"] for c in self.limit_cols], dtype=np.float32
        )

        # targets and limits are based on nutritional guidelines are based on me (22 years old, 5'4", ~114 lbs)
        self.phase_targets = {
            "luteal": np.array([
                75.0 * self.days,    # protein (g) - slightly elevated for luteal progesterone catabolism
                140.0 * self.days,   # complex_carbs (g) - slow-digesting starch to stabilize glucose/cravings
                28.0 * self.days,    # fiber (g) - hormone clearance + reduce cravings
                1100.0 * self.days,  # calcium (mg) - luteal fatigue/mood/water retention support
                18.0 * self.days,    # iron (mg) - good to load up on this before menstrual period
                340.0 * self.days,   # magnesium (mg) - relax muscles -> reduce cramps
                2600.0 * self.days,  # potassium (mg) - balance fluids, reduce bloating
                10.0 * self.days,    # zinc (mg) - progesterone support + anti-inflammatory
                15.0 * self.days,    # vitamin_d (ug) - improve progesterone levels + LOWER LUTEAL PHASE LENGTH
                1.6 * self.days,     # vitamin_b6 (mg) - serotonin/dopamine synthesis to boost mood
                1.4 * self.days,     # omega3 (g) - EPA + DHA + ALA anti-inflammatory
            ], dtype=np.float32),
        }
        self.weekly_target = self.phase_targets[self.phase]
        self.weekly_ceilings = np.array([
            35.0 * self.days,
            18.0 * self.days,
            2300.0 * self.days,
            2000.0 * self.days,
        ], dtype=np.float32)
        self.action_space = spaces.Discrete(self.num_foods)

        # state space vector:
        # [0]: normalized day (0 to 1)
        # [1]: normalized meal slot (0, 0.5, 1.0)
        # [2]: phase flag (0.0 = luteal, 1.0 = menstrual)
        # [3..8]: normalized daily nutrient progress (current / target)
        # [9..14]: normalized weekly average nutrient progress
        # [15..15+N]: normalized steps since each food was last eaten (to track recency)
        obs_dim = 2 + len(self.target_cols) + len(self.limit_cols) + self.num_foods
        self.observation_space = spaces.Box(
            low=0.0, high=5.0, shape=(obs_dim,), dtype=np.float32
        )

        # for reward shaping
        self.w_nutrient = 2.0    # marginal progress toward the 11 target nutrients
        self.w_limit = 1.5       # marginal overshoot past weekly limit ceilings
        self.w_target_over = 0.8 # penalize exceeding target goals to encourage picking low calorie foods like fruits and vegetables
        self.w_avoid = 0.5       # sugar-crash penalty

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        self.weekly_nutrients = np.zeros(len(self.target_cols), dtype=np.float32)
        self.weekly_limits = np.zeros(len(self.limit_cols), dtype=np.float32)
        self.steps_since_eaten = np.full(self.num_foods, float(self.max_steps), dtype=np.float32)
        self.weekly_plan = [[] for _ in range(self.days)]
        self.target_history = []
        self.limit_history = []

        return self._get_obs(), {}

    def _get_obs(self):
        day = self.step_count // self.steps_per_day
        meal_slot = (self.step_count % self.steps_per_day) // max(1, self.items_per_meal)
        weekly_progress = np.minimum(1.0, self.weekly_nutrients / self.weekly_target)
        limit_ratios = np.clip(self.weekly_limits / self.weekly_ceilings, 0.0, 2.0)
        recency_norm = np.clip(self.steps_since_eaten / float(self.max_steps), 0.0, 1.0)
        observation = np.concatenate([
            np.array([day / max(1, self.days - 1), meal_slot / max(1, self.meals_per_day - 1)], dtype=np.float32),
            weekly_progress,
            limit_ratios,
            recency_norm,
        ]).astype(np.float32)

        return observation

    def _compute_reward(
        self,
        action: int,
        prev_nutrients: np.ndarray,
        prev_limits: np.ndarray,
        terminated: bool,
    ) -> float:
        # positive rewards
        prev_progress = np.minimum(1.0, prev_nutrients / self.weekly_target)
        new_progress = np.minimum(1.0, self.weekly_nutrients / self.weekly_target)
        weighted_marginal_gain = float(np.sum(self.target_weights * (new_progress - prev_progress)))
        reward_target = (self.w_nutrient * weighted_marginal_gain)

        # penalties
        reward_penalty = 0.0
        # penalize when exceeding target goals by over 115%
        exceeded_target_cap = 1.15
        prev_target_over = np.maximum(0.0, (prev_nutrients / self.weekly_target) - exceeded_target_cap)
        new_target_over = np.maximum(0.0, (self.weekly_nutrients / self.weekly_target) - exceeded_target_cap)
        weighted_target_over = float(np.sum(self.target_weights * (new_target_over - prev_target_over)))
        reward_penalty -= self.w_target_over * weighted_target_over

        # penalize exceeding nutrient limits
        prev_limit_over = np.maximum(0.0, (prev_limits - self.weekly_ceilings) / self.weekly_ceilings)
        new_limit_over = np.maximum(0.0, (self.weekly_limits - self.weekly_ceilings) / self.weekly_ceilings)
        weighted_limit_over = float(np.sum(self.limit_weights * (new_limit_over - prev_limit_over)))
        reward_penalty -= self.w_limit * weighted_limit_over

        # penalize blood-sugar-crashes (high sugar > 15g AND low fiber < 2g) that worsen mood and energy
        sugars_val = self.food_limits[action, 0]
        fiber_val = self.food_targets[action, 2]
        if sugars_val > 15.0 and fiber_val < 2.0:
            reward_penalty -= self.w_avoid

        # penalize not meeting target goals by at least 80% at the end of an episode
        if terminated:
            under_target_goal = np.maximum(0.0, 0.80 - new_progress)
            reward_penalty -= 5.0 * float(np.sum(self.target_weights * under_target_goal))

        return reward_target + reward_penalty

    def step(self, action: int):
        action = int(action)
        day = self.step_count // self.steps_per_day
        self.weekly_plan[day].append(self.food_names[action])
        prev_nutrients = self.weekly_nutrients.copy()
        prev_limits = self.weekly_limits.copy()

        # add nutrients of selected food item, compute reward, update how long ago food items were eaten
        self.weekly_nutrients += self.food_targets[action]
        self.weekly_limits += self.food_limits[action]
        self.target_history.append(self.weekly_nutrients.copy())
        self.limit_history.append(self.weekly_limits.copy())
        self.step_count += 1
        terminated = self.step_count >= self.max_steps
        reward = self._compute_reward(action, prev_nutrients, prev_limits, terminated)
        self.steps_since_eaten += 1.0
        self.steps_since_eaten[action] = 0.0

        if self.render_mode == "human" and terminated:
            self.render()
        info = {
            "mean_target_completion": float(np.mean(np.minimum(1.0, self.weekly_nutrients / self.weekly_target))),
        }

        return self._get_obs(), float(reward), terminated, False, info

    # output recommended meal plan for the week
    # plots graphs showing the 15 tracked nutrients to show goals are met, limits are not exceeded, and no reward hacking is happening
    def render(self, save_path: str = None):

        # prints meal plan
        meal_labels = ["Meal 1", "Meal 2", "Meal 3"]
        print(f"=== {self.days} Day Plan ({self.phase.capitalize()} Phase) ===")
        for day_idx, day_food_items in enumerate(self.weekly_plan, start=1):
            print(f"[Day {day_idx}]:")
            for meal_idx in range(self.meals_per_day):
                start = meal_idx * self.items_per_meal
                end = start + self.items_per_meal
                meal_foods = day_food_items[start:end]
                label = (
                    meal_labels[meal_idx]
                    if meal_idx < len(meal_labels)
                    else f"Meal {meal_idx + 1}"
                )
                print(f"  - {label}: " + " + ".join(meal_foods))

        # shows the graphs per nutrient
        target_array = np.array(self.target_history)
        limit_array = np.array(self.limit_history)
        steps = np.arange(1, len(target_array) + 1)
        fig, axes = plt.subplots(3, 5, figsize=(18, 9))
        axes = axes.flatten()
        all_cols = self.target_cols + self.limit_cols
        all_data = np.hstack([target_array, limit_array])
        all_thresholds = np.concatenate([self.weekly_target, self.weekly_ceilings])
        for idx, col in enumerate(all_cols):
            ax = axes[idx]
            is_target = idx < len(self.target_cols)
            vals = all_data[:, idx]
            threshold = float(all_thresholds[idx])
            unit = self.nutrient_meta[col]["unit"]
            color = "#00a735" if is_target else "#bd0000"
            tag = "TARGET" if is_target else "LIMIT"
            ref_label = f"Goal: {threshold:.0f} {unit}" if is_target else f"Cap: {threshold:.0f} {unit}"

            ax.plot(steps, vals, color=color, linewidth=2.0)
            ax.axhline(threshold, color="gray", linestyle="--", linewidth=1.1, label=ref_label)
            y_max = max(threshold * 1.2, float(np.max(vals)) * 1.1, 1e-3)
            ax.set_ylim(0, y_max)
            ax.set_title(f"{col} ({tag})", fontsize=10, fontweight="bold")
            ax.set_ylabel(f"Nutrient Amount ({unit})", fontsize=9)
            ax.legend(loc="upper left", fontsize=8, frameon=True)
            ax.grid(True, alpha=0.25)
            if idx >= 10:
                ax.set_xlabel(f"Meal Step (1 to {self.max_steps})", fontsize=9)
        fig.suptitle("Nutrient Goal Trajectories", fontsize=13, fontweight="bold")
        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.show()

    # mask food items eaten in the last 2 days (at 2 items per meal, each day is 6 steps)
    # also mask specific foods if wanted, such as food allergies, religious observances, or foods someone just doesn't like
    def get_valid_action_mask(self, excluded_keywords: list[str] | None = None, cooldown: int = 12) -> np.ndarray:
        """
        Returns a boolean mask of shape (num_foods,): True = allowed action, False = masked out
        """
        two_day_mask = self.steps_since_eaten >= cooldown
        if excluded_keywords:
            pattern = "|".join(re.escape(keyword) for keyword in excluded_keywords)
            specific_items_mask = ~self.food_df["item_name"].str.contains(pattern, case=False, na=False).to_numpy()
            mask = two_day_mask & specific_items_mask

        return mask