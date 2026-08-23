from network import Network
from activation_function import ReLU, Sigmoid
from network_layer import Layer
import numpy as np

def main():
    print("test")
    np.random.seed()#picks random numbers based on system time to ensure its defferent each time

    #desired final product, XOR gate
    X = np.array([[0,0],
                  [0,1],
                  [1,0],
                  [1,1]
                ])
    y = np.array([[0],
                  [1],
                  [1],
                  [0]
                ])

    network = Network()
    network.add(Layer(2 , 8, ReLU()))
    network.add(Layer(8, 1, Sigmoid()))
    network.train(X ,y, epochs=10000, learning_rate=0.1)

    print(np.round(network.forward(X), 3))

if __name__ == "__main__":
  main()