from pathlib import Path

from model_pipeline import prepare_data, train_model, load_model


def test_prepare_data():
    x_train, x_test, y_train, y_test = prepare_data()
    assert len(x_train) > 0
    assert len(x_test) > 0
    assert len(y_train) == len(x_train)
    assert len(y_test) == len(x_test)


def test_train_model():
    x_train, x_test, y_train, y_test = prepare_data()
    model = train_model(x_train, y_train)
    predictions = model.predict(x_test)
    assert len(predictions) == len(y_test)


def test_load_model():
    if Path("classifier.joblib").exists():
        model = load_model()
        assert model is not None
