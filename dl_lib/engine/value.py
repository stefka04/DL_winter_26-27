class Value:
    def __init__(self, data: float):
        self.data = data

    def __repr__(self) -> str:
        return f"Value(data={self.data})"

    def __add__(self, other):
        if type(other) == Value:
            return Value(self.data + other.data)
        else:
            return Value(self.data + Value(other).data)

    def __mul__(self, other):
        if type(other) == Value:
            return Value(self.data * other.data)
        else:
            return Value(self.data * Value(other).data)
