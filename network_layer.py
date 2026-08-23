import numpy as np
#
class Layer:
    def __init__(self, inputs, neurons, activation):
        # sets weights and biases randomly
        self.weights = np.random.randn(inputs, neurons)*0.1 
        self.bias = np.zeros((1, neurons))
        self.activation = activation

    def forward(self, x):
        self.input = x
        self.weighted_sum = x @ self.weights + self.bias
        self.output = self.activation.forward(self.weighted_sum)
        return self.output

    def backward(self, gradient, learning_rate): 
        #checks how wrong its weights are and adjst them to the right direction
        gradient = self.activation.backward(gradient)
        d_weights =  self.input.T @ gradient
        d_bias = np.sum(gradient, axis=0, keepdims=True)
        gradient_input = gradient @ self.weights.T
        self.weights -= learning_rate * d_weights
        self.bias -= learning_rate *d_bias
        return gradient_input

