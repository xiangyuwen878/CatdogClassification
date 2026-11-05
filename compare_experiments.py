import json
import os

from config import RESULTS_DIR


EXPERIMENTS = (
    "baseline",
    "flip",
    "flip_calibrated",
    "augmentation",
    "flip_schedule8",
    "flip_schedule8_calibrated",
)
OPTIONAL_EXPERIMENTS = {
    "flip_calibrated",
    "flip_schedule8",
    "flip_schedule8_calibrated",
}


def load_result(experiment):
    path = os.path.join(RESULTS_DIR, f"{experiment}_evaluation.json")
    if not os.path.exists(path):
        if experiment in OPTIONAL_EXPERIMENTS:
            return None
        raise FileNotFoundError(
            f"缺少评估结果: {path}\n"
            f"请先运行: python evaluate.py --experiment {experiment}"
        )
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def main():
    loaded = {name: load_result(name) for name in EXPERIMENTS}
    results = {name: result for name, result in loaded.items() if result is not None}

    print("实验组         猫准确率    狗准确率    总体准确率")
    print("-" * 52)
    for name in results:
        result = results[name]
        cat_acc = result["classes"]["cats"]["accuracy"]
        dog_acc = result["classes"]["dogs"]["accuracy"]
        overall_acc = result["overall"]["accuracy"]
        print(f"{name:<15}{cat_acc:>8.2f}%{dog_acc:>11.2f}%{overall_acc:>12.2f}%")

    baseline_acc = results["baseline"]["overall"]["accuracy"]
    print("-" * 52)
    for name in results:
        if name == "baseline":
            continue
        difference = results[name]["overall"]["accuracy"] - baseline_acc
        print(f"{name} 相对 baseline 的总体准确率变化: {difference:+.2f} 个百分点")


if __name__ == "__main__":
    main()
