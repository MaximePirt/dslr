import numpy as np

tolerance = 1e-5

def sigmoid(z):
	"""
		Compute the sigmoid of z
		Input : z : A scalar or numpy array of any size.
		Output : s : sigmoid(z)
	"""
	z = np.clip(z, -500, 500)  # Clip to avoid overflow
	s = 1 / (1 + np.exp(-z))
	return s

def calc_std_deviation(args, mean):
	'''
		This function calcul dataset standard deviation
		Input : 	args - data which need to be calculate
					mean 
		Output : deviation
	'''

	tmp_var = (args - mean.values) ** 2

	variance = np.sum(tmp_var, axis=0)
	variance = variance / len(args)
	deviation = variance ** (1/2)
	return deviation

def calc_probabilities(X, theta):
	'''
		Compute the predicted probabilities: sigmoid(X @ theta)
		Input : X - features with bias column (m, n+1)
				theta - model parameters (n+1,)
		Output : probabilities in ]0, 1[ (m,)
	'''
	calc = np.dot(X, theta)
	sig = sigmoid(calc)

	return sig


def calc_gradient(X, Y, F):
	'''
		Compute the gradient of the log-loss: (1/m) * X.T @ (F - Y)
		Input : X - features with bias column (m, n+1)
				Y - binary labels 0/1 (m,)
				F - predicted probabilities from calc_probabilities (m,)
		Output : gradient (n+1,)
	'''
	Error = F - Y
	gradient = (1/Y.size) * (X.T @ Error)
	return gradient

def cost_function(H, Y):
	'''
		Compute the log-loss (binary cross-entropy)
		Input : H - predicted probabilities from calc_probabilities (m,)
				Y - binary labels 0/1 (m,)
		Output : cost (scalar)
	'''

	H = np.clip(H, 1e-10, 1 - 1e-10)  # Clip to avoid log(0)
	cost = (-1/Y.size) * (Y.T @ np.log(H) + (1 - Y).T @ np.log(1 - H))
	return cost

def probability(X, theta):
	"""
		Calcul the probability of each house for a given sample.
		X = matrice [sample]
		theta = matrice [thetas for each house]
	"""
	probabilities = sigmoid(np.dot(X, theta.T))
	return probabilities

def house_index(probabilities):
	"""
		Choose the house with the highest probability for each sample.
		probabilities = matrice [probabilities for each house]
	"""
	choices = np.argmax(probabilities, axis=1)
	return choices



def build_design_matrix(args):
	"""
		Build the design matrix.
		Convert args (DataFrame or array-like, any shape (m, n))
		into a float NumPy array, then prepend a column of 1s
		to represent the bias (intercept) term.
		Input :		args : data of shape (m, n)
					(m = samples, n = features)
		Output : 	X : np.array of shape (m, n + 1),
					first column filled with 1s
	"""

	X_design = np.array((args), dtype=float)
	onesX = np.ones((X_design.shape[0], 1), dtype=float)
	X = np.concatenate((onesX, X_design), axis=1)

	return X


def training(X, Y, batch_size=None, max_epochs=500000, learning_rate=0.3):
	"""
		Train a binary logistic regression model with gradient descent.
		Input :		X : design matrix (m, n + 1), first column of 1s
					Y : binary labels (m,), 0 or 1
					batch_size : None = batch GD, 1 = SGD,
					other value < m = mini-batch GD
					max_epochs : maximum number of epochs
					learning_rate : step size for gradient descent : 0.3 for batch GD, 0.1 for mini-batch GD, 0.01 for SGD
		Output :	theta : trained weights (n + 1,)
					cost_list : cost at each epoch
					(None, None) if the training diverges
	"""

	cost_list = []
	theta = np.zeros(X.shape[1], dtype=float)
	rng = np.random.default_rng(42) # 42 is the seed for consistency in results only to make assesment easier, can be removed to have differents results each time
	m = X.shape[0]
	if batch_size is None or batch_size <= 0 or batch_size > m:
		if batch_size is not None:
			print("Warning: batch_size is invalid or not provided, using the entire dataset as a single batch.")
		batch_size = m
	for i in range(max_epochs):
		p = rng.permutation(m)
		X_shuffled = X[p]
		Y_shuffled = Y[p]
		for start in range(0, m, batch_size):
			X_batched = X_shuffled[start:start + batch_size]
			Y_batched = Y_shuffled[start:start + batch_size]

			F = calc_probabilities(X_batched, theta)
			gradient = calc_gradient(X_batched, Y_batched, F)
			if not np.isfinite(gradient).all():
				print("Training stopped : gradient is not finite.")
				return None, None
			tmptheta = gradient * learning_rate
			theta = theta - tmptheta
		cost_list.append(cost_function(calc_probabilities(X, theta), Y))
		if np.isfinite(cost_list[-1]) == False:
			print("Training stopped : cost is not finite.")
			return None, None
		if i > 0 and abs(cost_list[-1] - cost_list[-2]) < tolerance:
			print("Training stopped : cost converged.")
			print("epochs:", i)
			print("final cost:", cost_list[-1])
			return theta, cost_list


	print("Training stopped : max epochs reached.")

	return theta, cost_list