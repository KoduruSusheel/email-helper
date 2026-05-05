import json
import os
import re
from dotenv import load_dotenv
from generate import GenerateEmail
from evaluate import LLMEvaluator
import matplotlib.pyplot as plt

# ---------------- ENV ----------------
load_dotenv()

MODEL_GEN = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4.1")
MODEL_JUDGE = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o-mini")

generator = GenerateEmail(model=MODEL_GEN)
evaluator = LLMEvaluator(model=MODEL_JUDGE)

DATASETS = {
    "SHORTEN": (
        "C:\\Users\\User\\Desktop\\ServicenowAI\\ai_bootcamp_starter\\datasets\\shorten.jsonl",
        "shorten",
    ),
    "LENGTHEN": (
        "C:\\Users\\User\\Desktop\\ServicenowAI\\ai_bootcamp_starter\\datasets\\lengthen.jsonl",
        "lengthen",
    ),
    "TONE": (
        "C:\\Users\\User\\Desktop\\ServicenowAI\\ai_bootcamp_starter\\datasets\\tone.jsonl",
        "tone",
    ),
}

# ---------------- HELPERS ----------------
def load_jsonl(path):
    if not os.path.exists(path):
        print(f"❌ File not found: {path}")
        return []

    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def extract_score(text):
    if not text:
        return None
    match = re.search(r"([0-5])\s*(/5)?", text)
    return int(match.group(1)) if match else None


def evaluate_dataset(records, name, action, max_samples=10):
    faith, comp, rob = [], [], []

    print(f"\n{name} RESULTS")
    print("-" * 40)

    used = 0

    for rec in records:
        if used >= max_samples:
            break

        original = rec.get("content", "").strip()
        if not original:
            continue

        try:
            if action == "tone":
                generated = generator.generate(
                    "tone", original, tone_type="Professional"
                )
            else:
                generated = generator.generate(action, original)
        except Exception as e:
            print("⚠️ Generation failed:", e)
            continue

        try:
            f = extract_score(
                evaluator.judge_faithfulness(original, generated)
            )
            c = extract_score(
                evaluator.judge_completeness(original, generated)
            )
            r = extract_score(
                evaluator.judge_robustness(original, generated)
            )
        except Exception as e:
            print("⚠️ Evaluation failed:", e)
            continue

        if None not in (f, c, r):
            faith.append(f)
            comp.append(c)
            rob.append(r)
            used += 1
            print(f"✓ Evaluated sample {used}")

    if used == 0:
        print("⚠️ No valid samples evaluated")
        return None

    print(f"Faithfulness Avg : {sum(faith) / used:.2f}")
    print(f"Completeness Avg : {sum(comp) / used:.2f}")
    print(f"Robustness Avg   : {sum(rob) / used:.2f}")
    print(f"Samples Used    : {used}")

    return faith, comp, rob


# ---------------- MAIN ----------------
if __name__ == "__main__":

    fig, axes = plt.subplots(nrows=3, ncols=2, figsize=(14, 12))
    fig.suptitle("LLM Email Evaluation Results", fontsize=16)

    row = 0

    for name, (path, action) in DATASETS.items():
        records = load_jsonl(path)
        result = evaluate_dataset(records, name, action)

        if result is None:
            continue

        faith, comp, rob = result

        # -------- BAR PLOT (Averages) --------
        axes[row, 0].bar(
            ["Faithfulness", "Completeness", "Robustness"],
            [
                sum(faith) / len(faith),
                sum(comp) / len(comp),
                sum(rob) / len(rob),
            ]
        )
        axes[row, 0].set_ylim(0, 5)
        axes[row, 0].set_title(f"{name} – Average Scores")
        axes[row, 0].set_ylabel("Score (0–5)")

        # -------- LINE PLOT (Trends) --------
        axes[row, 1].plot(faith, label="Faithfulness")
        axes[row, 1].plot(comp, label="Completeness")
        axes[row, 1].plot(rob, label="Robustness")
        axes[row, 1].set_ylim(0, 5)
        axes[row, 1].set_title(f"{name} – Score Trend")
        axes[row, 1].set_xlabel("Sample Index")
        axes[row, 1].legend()

        row += 1

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.show()

