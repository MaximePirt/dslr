import numpy as np
import sys
import argparse

from parsing import standard_data, create_file, extract_datas_from_csv, mean_datas, house_binary, HOUSES, FEATURES
from calcul import training, build_design_matrix, probability, house_index


ALGORITHMS = {
		"batch": (None, 0.3), # batch gradient descent
		"mini-batch": (32, 0.1), # mini-batch gradient descent
		"sgd": (1, 0.01) # stochastic gradient descent
} # Name, (batch_size, learning_rate)

def validation_accuracy(validate, validate_houses, thetas, mean, std_deviation):
	'''
		Predict the house of each student and print the model accuracy.

		Input : 	validate, validate_houses - features and true houses
					thetas, mean, std_deviation - trained parameters
		Output :	accuracy - ratio of correct predictions (0 to 1)
	'''
	print("Validating on dataset...")

	validate, _ = mean_datas(validate, mean)
	validate, _ = standard_data(validate, mean, std_deviation)

	X_validate = build_design_matrix(validate)

	prob = probability(X_validate, thetas)
	index = house_index(prob)

	house = np.array([HOUSES[i] for i in index])

	accuracy = np.mean(house == validate_houses)
	print(f"accuracy: {accuracy * 100:.2f}%")
	return accuracy

def train_loop(train, train_houses, algorithm_settings):
	'''
		Standardise the data and train one classifier per house (One-vs-Rest).

		Input : 	train, train_houses - features and true houses
					algorithm_settings - batch_size and learning_rate
		Output :	thetas (one row per house), error (None or 1),
					mean, std_deviation
	'''
	print("Training on dataset...")
	train, mean = mean_datas(train)
	train, std_deviation = standard_data(train, mean)
	batch_size, learning_rate = algorithm_settings

	Y_train = house_binary(train_houses)
	
	X = build_design_matrix(train)

	thetas = np.zeros((0, X.shape[1]), dtype=float)  # Initialize an empty array to store thetas for each house
	cost_list = [[] for _ in range(Y_train.shape[1])]
	for k in range(Y_train.shape[1]):
		print(f"Training for house {k}...")
		res, cost = training(X, Y_train[:, k], batch_size=batch_size, learning_rate=learning_rate, max_epochs=500000)
		if res is None:
			print(f"Error, training failed for house {k}")
			return None, 1, None, None
		thetas = np.append(thetas, [res], axis=0)
		cost_list[k] = cost

		print(f"Training for house {k} completed.")
	print("All trainings completed.")
	return thetas, None, mean, std_deviation



def parse_args():
	'''
		Parse the arguments : <dataset.csv> [-v] [-al batch|mini-batch|sgd].

		Input : 	None - reads sys.argv
		Output :	args - dataset (path), validate (True if --validate),
						algorithm (batch by default)
	'''
	parser = argparse.ArgumentParser(description='Train a logistic regression model on the provided dataset.')
	parser.add_argument('dataset', type=str, help='Path to the dataset CSV file.')
	parser.add_argument('-v', '--validate', action='store_true', help='If set, train on 80%% of the data and validate on the remaining 20%%.')
	parser.add_argument('-al', '--algorithm', type=str, choices=list(ALGORITHMS), default='batch', help='Choose the training algorithm: batch, mini-batch, or sgd (default: batch).')
	return parser.parse_args()

def main():
	'''
		Train the model on the dataset and save the parameters to a csv file.
		With --validate : train on 80%, print accuracy, save nothing.
	'''

	# Check arguments

	args = parse_args()
	dataset = args.dataset
	precision_mode = args.validate
	algorithm = args.algorithm
	algorithm_settings = ALGORITHMS[args.algorithm]
	print(f"Using algorithm: {algorithm}, with arguments {algorithm_settings}")
	datas, houses, _ = extract_datas_from_csv(dataset)
	if datas is None or houses is None:
		sys.exit(1)

	# Split dataset into training and validation sets
	if precision_mode == True:
		dslice = int(len(datas) * 0.8)
		train, validate = datas[:dslice], datas[dslice:]
		train_houses, validate_houses = houses[:dslice], houses[dslice:]
	else:
		train = datas
		train_houses = houses

	thetas, error, mean, std_deviation = train_loop(train, train_houses, algorithm_settings)
	if error is not None:
		sys.exit(1)

	# Check precision on the validation dataset
	if precision_mode == True:
		print("Validation accuracy : ")
		validation_accuracy(validate, validate_houses, thetas, mean, std_deviation)
		print("Train accuracy : ")
		validation_accuracy(train, train_houses, thetas, mean, std_deviation)
		print("Currently in precision_mode, will not save parameters becauses model is only trained on 80% of the datas.")

	# Create file and put training variables inside
	else:
		print("Saving trained parameters to file...")
		create_file(thetas, mean, std_deviation, FEATURES, HOUSES, filename="models/trained_params.csv")

	print("End of Program.")
	return

if __name__ == "__main__":
	main()