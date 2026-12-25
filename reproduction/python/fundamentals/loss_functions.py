
def validate_inputs(y_true, y_pred):
    if len(y_true) != len(y_pred):
        raise ValueError("Input dimensions do not match.")

    if len(y_true) == 0:
        raise ValueError("Empty inputs.")


def mse(y_true, y_pred):
    validate_inputs(y_true, y_pred)

    total = 0.0

    for i in range(len(y_true)):
        error = y_pred[i] - y_true[i]
        total += error ** 2

    return total / len(y_true)


def mae(y_true, y_pred):
    validate_inputs(y_true, y_pred)

    total = 0.0

    for i in range(len(y_true)):
        error = y_pred[i] - y_true[i]
        total += abs(error)

    return total / len(y_true)


def huber_loss(y_true, y_pred, delta=1.0):
    validate_inputs(y_true, y_pred)

    if delta <= 0:
        raise ValueError("Delta must be positive.")

    total = 0.0

    for i in range(len(y_true)):
        error = abs(y_pred[i] - y_true[i])

        if error <= delta:
            total += 0.5 * error ** 2
        else:
            total += delta * (error - 0.5 * delta)

    return total / len(y_true)


if __name__ == "__main__":

    clean = [100, 120, 140, 160]
    predicted = [110, 115, 135, 170]

    print("MSE:", mse(clean, predicted))
    print("MAE:", mae(clean, predicted))
    print("Huber:", huber_loss(clean, predicted))

    assert abs(mse(clean, predicted) - 62.5) < 1e-10
    assert abs(mae(clean, predicted) - 7.5) < 1e-10
    assert abs(huber_loss(clean, predicted) - 7.0) < 1e-10

    assert mse(clean, clean) == 0
    assert mae(clean, clean) == 0
    assert huber_loss(clean, clean) == 0

    print("All loss function tests passed.")
