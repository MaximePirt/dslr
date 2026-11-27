import numpy as np

learningRate = 0.1
max_iterations = 5000000
tolerance = 1e-9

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
		TODO: Implement sigmoidal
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


def training(datas, theta):
	''' Linear regression calcul using two matrices
		X is exemple value, theta is variables
		Y is real prices
		X = [m1, m2, m3 , mn],
		theta = [a, b]
		return theta = [a, b] after training
		'''

	X = build_design_matrix(datas.km)
	Y = np.array(datas.price, dtype=float).reshape(-1, 1)

	for i in range(max_iterations):
		F = calc_linear(X, theta).reshape(-1,1)
		gradient = calc_gradient(X, Y, F)

		if not np.isfinite(gradient).all():
			print("Training stopped : gradient is not finite.")
			print("Gradient :", gradient)
			print("Iterations :", i)
			return None
		elif np.linalg.norm(gradient) < tolerance:
			print("Training stopped : gradient converged.")
			print("Gradient norm :", np.linalg.norm(gradient))
			print("Iterations :", i)
			return theta
		tmptheta = gradient * learningRate
		theta = theta - tmptheta
	print("Training stopped : max iterations.")

	return theta