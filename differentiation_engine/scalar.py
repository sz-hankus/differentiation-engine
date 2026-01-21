import math

class Scalar:
    value: float
    grad: float

    inputs: list["Scalar"]
    inputs_relative_grads: list[float] # gradients relative to each input

    def __init__(
            self,
            value: float,
            inputs: list["Scalar"] | None = None,
            inputs_relative_grads: list[float] | None = None
            ) -> None:
        self.value = value
        self.grad = 0.0
        self.inputs = inputs or []
        self.inputs_relative_grads = inputs_relative_grads or []

    def __repr__(self) -> str:
        return f"Scalar(value={self.value}, grad={self.grad})"

    def backward(self):
        self.grad = 1.0

        # construct graph in topological order
        topo: list["Scalar"] = []
        visited = set()
        def build_topo(node: "Scalar"):
            if node not in visited:
                visited.add(node)
                for inp in node.inputs:
                    build_topo(inp)
                topo.append(node)

        build_topo(self)

        # traverse the graph in reverse topological order
        # (from the root of the tree to the leaves)
        for node in reversed(topo):
            node._backward()

    def _backward(self):
        for inp, relative_grad in zip(self.inputs, self.inputs_relative_grads):
            inp.grad += self.grad * relative_grad

    # operator overloads

    def __add__(self, other: "Scalar | float") -> "Scalar":
        if isinstance(other, Scalar):
            return self._add_scalar(other)
        else:
            return self._add_float(other)
    
    def __radd__(self, other: "Scalar | float"):
        return self.__add__(other)

    def _add_scalar(self, other: "Scalar") -> "Scalar":
        return Scalar(
            value=self.value + other.value,
            inputs=[self, other],
            inputs_relative_grads=[1, 1]
            )

    def _add_float(self, other: float) -> "Scalar":
        return Scalar(
            value=self.value + other,
            inputs=[self],
            inputs_relative_grads=[1]
            )
    

    def __sub__(self, other: "Scalar | float") -> "Scalar":
        if isinstance(other, Scalar):
            return self + (other * -1)
        else:
            return self + (-other)

    def __mul__(self, other: "Scalar | float") -> "Scalar":
        if isinstance(other, Scalar):
            return self._mul_scalar(other)
        else:
            return self._mul_float(other)

    def _mul_scalar(self, other: "Scalar") -> "Scalar":
        return Scalar(
            value=self.value * other.value,
            inputs=[self, other],
            inputs_relative_grads=[other.value, self.value]
            )

    def _mul_float(self, other: float) -> "Scalar":
        return Scalar(
            value=self.value * other,
            inputs=[self],
            inputs_relative_grads=[other]
            )

    # used in MSE
    def __pow__(self, other: "Scalar | float") -> "Scalar":
        if isinstance(other, Scalar):
            return self._pow_scalar(other)
        else:
            return self._pow_float(other)
    
    def _pow_scalar(self, other: "Scalar") -> "Scalar":
        return Scalar(
            value=self.value ** other.value,
            inputs=[self, other],
            inputs_relative_grads=[
                other.value * self.value ** (other.value - 1),
                self.value ** other.value * math.log(self.value)
                ]
            )
    
    def _pow_float(self, other: float) -> "Scalar":
        return Scalar(
            value=self.value ** other,
            inputs=[self],
            inputs_relative_grads=[
                other * self.value ** (other - 1)
                ]
            )
    
    # activation function
    def ReLU(self):
        return Scalar(
            value=self.value if self.value > 0 else 0,
            inputs=[self],
            inputs_relative_grads=[1 if self.value > 0 else 0]
            )

    # some other derivatives just for fun :)


    @staticmethod
    def sin(scalar: "Scalar"):
        return Scalar(
            value=math.sin(scalar.value),
            inputs=[scalar],
            inputs_relative_grads=[math.cos(scalar.value)]
            )

    @staticmethod
    def cos(scalar: "Scalar"):
        return Scalar(
            value=math.cos(scalar.value),
            inputs=[scalar],
            inputs_relative_grads=[-1 * math.sin(scalar.value)]
            )

    @staticmethod
    def exp(scalar: "Scalar"):
        return Scalar(
            value=math.exp(scalar.value),
            inputs=[scalar],
            inputs_relative_grads=[math.exp(scalar.value)]
            )
