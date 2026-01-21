from differentiation_engine.scalar import Scalar

def MSELoss(predicted: list[Scalar], target: list[Scalar]) -> Scalar:
    assert len(predicted) == len(target), "Predicted and target lists must have the same length."

    n = len(predicted)
    squared_errors = [
        (y_pred - y) ** 2 for y_pred, y in zip(predicted, target)
    ]

    return sum(squared_errors, start=Scalar(0.0)) * (1.0 / n)