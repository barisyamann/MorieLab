
def forward(x, weight):
    return x * weight


def loss_function(prediction, target):
    return (prediction - target) ** 2


def compute_gradient(x, prediction, target):
    return 2 * (prediction - target) * x


def update_weight(weight, gradient, learning_rate):
    return weight - learning_rate * gradient


def train(x, target, weight, learning_rate, epochs):

    history = []

    for epoch in range(epochs):

        # Forward propagation
        prediction = forward(x, weight)

        # Loss calculation
        loss = loss_function(prediction, target)

        # Gradient calculation
        gradient = compute_gradient(
            x,
            prediction,
            target
        )

        history.append({
            "epoch": epoch,
            "weight": weight,
            "prediction": prediction,
            "loss": loss,
            "gradient": gradient
        })

        print(
            f"Epoch: {epoch:02d} | "
            f"Weight: {weight:.6f} | "
            f"Prediction: {prediction:.6f} | "
            f"Loss: {loss:.8f} | "
            f"Gradient: {gradient:.6f}"
        )

        # Parameter update
        weight = update_weight(
            weight,
            gradient,
            learning_rate
        )

    return weight, history


if __name__ == "__main__":

    x = 2.0
    target = 6.0

    initial_weight = 1.0
    learning_rate = 0.1
    epochs = 10

    final_weight, history = train(
        x,
        target,
        initial_weight,
        learning_rate,
        epochs
    )

    final_prediction = forward(x, final_weight)
    final_loss = loss_function(
        final_prediction,
        target
    )

    print("\nTraining completed.")
    print("Final weight:", final_weight)
    print("Final prediction:", final_prediction)
    print("Final loss:", final_loss)

    assert abs(final_weight - 3.0) < 1e-5
    assert final_loss < history[0]["loss"]

    print("Gradient descent tests passed.")
