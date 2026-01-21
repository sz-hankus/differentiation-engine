from differentiation_engine.scalar import Scalar
import random


class Neuron:
    """
    A single neuron with n weights for n inputs and a bias.
    """

    weights: list[Scalar]
    bias: Scalar

    def __init__(self, n_inputs: int) -> None:
        self.weights = [Scalar(random.uniform(-1, 1)) for _ in range(n_inputs)]
        self.bias = Scalar(0.0)

    def __call__(self, inputs: list[Scalar]) -> Scalar:
        return self.forward(inputs)

    def forward(self, inputs: list[Scalar]) -> Scalar:
        assert len(inputs) == len(self.weights)

        weighted_sum: Scalar = sum(
            ((w * inp) for w, inp in zip(self.weights, inputs)),
            start=Scalar(0.0),
        )
        return weighted_sum + self.bias

    def backward(self):
        for weight in self.weights:
            weight.backward()
        self.bias.backward()
    
    def parameters(self) -> list[Scalar]:
        return self.weights + [self.bias]



class Layer:
    """
    A fully connected layer of neurons.
    """

    neurons: list[Neuron]

    def __init__(self, in_features: int, out_features: int) -> None:
        self.neurons = [Neuron(in_features) for _ in range(out_features)]

    def __call__(self, inputs: list[Scalar]) -> list[Scalar]:
        return self.forward(inputs)

    def forward(self, inputs: list[Scalar]) -> list[Scalar]:
        return [neuron(inputs) for neuron in self.neurons]

    def backward(self):
        for neuron in self.neurons:
            neuron.backward()

    def zero_grad(self):
        for neuron in self.neurons:
            for param in neuron.parameters():
                param.grad = 0.0
    
    def parameters(self) -> list[Scalar]:
        params: list[Scalar] = []
        for neuron in self.neurons:
            params.extend(neuron.parameters())
        return params

