import argparse

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="Churn_Modelling.csv")
    parser.add_argument("--model", default="classifier.joblib")
    parser.add_argument("--action", choices=["train", "evaluate"], default="train")
    args = parser.parse_args()

    x_train, x_test, y_train, y_test = prepare_data(args.data)

    if args.action == "train":
        model = train_model(x_train, y_train)
        evaluate_model(model, x_test, y_test)
        save_model(model, args.model)
        print("Modèle sauvegardé !")

    else:
        model = load_model(args.model)
        evaluate_model(model, x_test, y_test)


if __name__ == "__main__":
    main()
