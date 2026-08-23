import numpy as np   
#Relu deletes any negative number and keeps all the positives, 
#while Sigmoid squeezes any number between 0 and 1

#Relu is fast and avoids vanishing gradient, where network learning slows exponentionally
#Sigmoid is used at the end as final probability must be between 0 and 1

class ReLU:
    def forward(self, x):
        self.input = x
        return np.maximum(0,x)
    
    def backward(self, gradient):
        return gradient*(self.input > 0)

class Sigmoid:
    def forward(self, x):
        self.output = 1 / (1 + np.exp(-x))  
        return self.output
    
    def backward(self, gradient):
        return gradient*self.output*(1-self.output)