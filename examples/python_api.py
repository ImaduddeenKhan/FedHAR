"""Run from the repository after installing with pip install -e ."""

from pathlib import Path

from fedhar.data import demo_dataset
from fedhar.experiment import Config, run_experiment
from fedhar.model import Predictor


def main():
    data = demo_dataset()
    output = Path("runs/api-example")
    result = run_experiment(data, output, Config(rounds=8))
    predictor = Predictor.load(output / "model.npz")
    labels = predictor.predict(data.rows("test")[0][:5], data.feature_names)
    print("Synthetic demonstration, not real-world HAR evaluation")
    print("Macro-F1:", result["test"]["macro_f1"])
    print("Predictions:", [predictor.class_names[i] for i in labels])


if __name__ == "__main__":
    main()
