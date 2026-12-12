import sys

from production_app.main import run_prediction, run_training


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in ("train", "predict"):
        print("Usage: python run.py [train|predict]")
        sys.exit(1)

    if sys.argv[1] == "train":
        run_training()
    else:
        run_prediction()


if __name__ == "__main__":
    main()
