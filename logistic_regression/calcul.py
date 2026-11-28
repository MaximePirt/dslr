import numpy as np

learningRate = 0.1
max_iterations = 500000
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

def calc_linear(mileage, theta):
	'''
		Calcul the linear regression ax+b from matricial shape
		Then add  sigmoidal
	'''
	calc = np.dot(mileage, theta)
	sig = sigmoid(calc)

	return sig


def calc_gradient(X, Y, F):
	'''
		Calcul the gradient of the cost function.
		Error = diff between calc_linear and real price
		F = matrice [linear regression]
		Y = matrice [price, ]
		X = matrice [mileage n, 1]
		gradient[0] = (1/m) * sum(Error)
		gradient[1] = (1/m) * sum(Error * X)
	'''
	Error = F - Y
	gradient = (1/Y.size) * (X.T @ Error)
	return gradient

def cost_function(H, Y):
	'''
		Calcul the cost function of the logistic regression.
		H = matrice [sigmoid of linear regression]
		Y = matrice [houses]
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


def training(X, Y):
	"""
		Train a binary logistic regression model with batch gradient descent.
		Stops when the cost variation between two iterations is below
		`tolerance`, when the gradient is not finite, or after
		`max_iterations`.
		Input :		X : np.array of shape (m, n + 1), design matrix
					(first column filled with 1s for the bias)
					Y : np.array of shape (m,), binary labels (0 or 1)
					(1 = sample belongs to the house, 0 = other)
		Output :	theta : np.array of shape (n + 1,), trained weights
					(theta[0] = bias)
					cost_list : list of the cost at each iteration
					Returns (None, None) if the gradient diverges.
	"""

	cost_list = []
	theta = np.zeros(X.shape[1], dtype=float)
	for i in range(max_iterations):
		F = calc_linear(X, theta)
		gradient = calc_gradient(X, Y, F)
		cost_list.append(cost_function(F, Y))
		if not np.isfinite(gradient).all():
			print("Training stopped : gradient is not finite.")
			print("Gradient :", gradient)
			print("Iterations :", i)
			return None, None
		elif i > 0 and abs(cost_list[-1] - cost_list[-2]) < tolerance:
			print("Training stopped : cost converged.")
			print("Final cost:", cost_list[-1])
			print("Iterations :", i)
			return theta, cost_list
		tmptheta = gradient * learningRate
		theta = theta - tmptheta
	print("Training stopped : max iterations.")

	return theta, cost_list