import numpy as np

from numba import njit, prange



@njit(nogil=True)
def sgd_loop(X_train, y_train, weights, lr, n_samples):
    '''
        Numba optimized SGD loop

    '''

        
        
    for sample in range(n_samples):
            #   current sample and target
        X_sample = X_train[sample]
        y_sample = y_train[sample]



        y_pred = np.dot(X_sample, weights)

        error = y_sample - y_pred

            
        weights += lr * (error) * X_sample

    return weights





class LinearRegression:
    '''
    Linear Regression via LMS(Least Mean Square) &   Stochastic Gradient Descent
    
    '''

    def __init__(self, lr=0.001, n_iters=1000):
        self.lr=lr
        self.n_iters=n_iters
        self.cost_history=[]


    def _compute_cost(self, X, y):
        ''' Compute the least squares cost function '''
        predictions = np.dot(X, self._weights)
        cost = np.mean((y - predictions) ** 2) / 2
        return cost

    def fit(self, X_train, y_train):
        # Parameters
        n_samples, n_features = X_train.shape
        X_train = np.array(X_train)
        y_train = np.array(y_train)

        #   Initialize weights with bias
        self._weights = np.random.randn(n_features + 1)

        X_train_bias = np.column_stack([np.ones(n_samples), X_train])


        #   run SGD loop
        for epoch in range(self.n_iters):
            self._weights = sgd_loop(X_train_bias, y_train, self._weights, self.lr, n_samples)
            cost = self._compute_cost(X_train_bias, y_train)
            self.cost_history.append(cost)
        
        return self
        
    

    def predict(self, X_test):

        test_samples = X_test.shape[0]
        test_with_bias = np.column_stack([np.ones(test_samples), X_test])

        return np.dot(test_with_bias, self._weights)

    def plot_cost_history(self):
        '''Plot the cost history over epochs'''
        import matplotlib.pyplot as plt

        if not self.cost_history:
            raise ValueError("No cost history found. Please fit the model first.")
            return
        
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, len(self.cost_history) + 1), self.cost_history, 'r-', linewidth=2)
        plt.title('Cost History over Epochs')
        plt.xlabel('Epochs')
        plt.ylabel('Cost')
        plt.grid(True, alpha=0.3)
        plt.show()

        print(f'initial cost: {self.cost_history[0]}')
        print(f'final cost: {self.cost_history[-1]}')
