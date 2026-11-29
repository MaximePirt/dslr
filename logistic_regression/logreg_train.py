import numpy as np
import sys
from parsing import standard_data, create_file, extract_datas_from_csv, mean_datas, house_binary, HOUSES, FEATURES
from calcul import training, build_design_matrix, probability, house_index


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

def train_loop(train, train_houses):
	'''
		Standardise the data and train one classifier per house (One-vs-Rest).

		Input : 	train, train_houses - features and true houses
		Output :	thetas (one row per house), error (None or 1),
					mean, std_deviation
	'''
	print("Training on dataset...")
	train, mean = mean_datas(train)
	train, std_deviation = standard_data(train, mean)

	Y_train = house_binary(train_houses)
	
	X = build_design_matrix(train)

	thetas = np.zeros((0, X.shape[1]), dtype=float)  # Initialize an empty array to store thetas for each house
	cost_list = [[] for _ in range(Y_train.shape[1])]
	for k in range(Y_train.shape[1]):
		print(f"Training for house {k}...")
		res, cost = training(X, Y_train[:, k])
		if res is None:
			print(f"Error, training failed for house {k}")
			return None, 1, None, None
		thetas = np.append(thetas, [res], axis=0)
		cost_list[k] = cost

		print(f"Training for house {k} completed.")
	print("All trainings completed.")
	return thetas, None, mean, std_deviation

def arg_handler(argv):
	'''
		Check the arguments : <dataset.csv> [--validate].

		Input : 	argv - sys.argv
		Output :	error (None or 1), precision_mode (True if --validate)
	'''
	arglen = len(argv)
	precision_mode = False
	if arglen < 2 or arglen > 3:
		print("Error, wrong number of arguments, may enter the dataset path as argument")
		return 1, False
	if not arglen == 2 and argv[2] != "--validate":
		print("Error, please provide dataset path with, or without --validate flag")
		return 1, False
	if arglen == 3 and argv[2] == "--validate":
		precision_mode = True
	return None, precision_mode


def main():
	'''
		Train the model on the dataset and save the parameters to a csv file.
		With --validate : train on 80%, print accuracy, save nothing.
	'''

	# Check arguments
	error, precision_mode = arg_handler(sys.argv)
	if error is not None:
		sys.exit(1)
	datas, houses, features, _ = extract_datas_from_csv(sys.argv[1])
	if datas is None or houses is None or features is None:
		print("Error, dataset is empty or not found")
		sys.exit(1)


	# Split dataset into training and validation sets
	if precision_mode == True:
		dslice = int(len(datas) * 0.8)
		train, validate = datas[:dslice], datas[dslice:]
		train_houses, validate_houses = houses[:dslice], houses[dslice:]
	else:
		train = datas
		train_houses = houses

	thetas, error, mean, std_deviation = train_loop(train, train_houses)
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