import numpy as np
import matplotlib.pyplot as plt
import sys
from pathlib import Path
from parsing import standard_data, create_file, unstandard_data, extract_datas_from_csv, mean_datas, house_binary, HOUSES, FEATURES
from calcul import training, calc_linear, build_design_matrix, probability, house_index


def main():
	""" 
		Main program function
		It takes the dataset, standardise it, then train thetas using linear regression
		After training, it unstandardise thetas and save them into a csv file
	"""

	# Check arguments
	if not len(sys.argv) == 2:
		print("Error, wrong number of arguments, may enter the dataset path as argument")
		return 1
	raw_datas, houses, features, _ = extract_datas_from_csv(sys.argv[1])
	if raw_datas is None or houses is None or features is None:
		print("Error, dataset is empty or not found")
		return 1

	datas = raw_datas.copy()

	# Split dataset into training and validation sets
	train, validate = datas[:int(len(datas) * 0.8)], datas[int(len(datas) * 0.8):]
	train_houses, validate_houses = houses[:int(len(houses) * 0.8)], houses[int(len(houses) * 0.8):]


	# Train the model on the training dataset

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
			return 1
		# theta = unstandard_data(theta, mean, std_deviation)
		thetas = np.append(thetas, [res], axis=0)
		cost_list[k] = cost

		print(f"Training for house {k} completed.")
	print("All trainings completed. Saving thetas to file...")
	print(thetas.shape)
	print(thetas)

	# Check precision on the validation dataset

	print("Validating on dataset...")

	validate, _ = mean_datas(validate, mean)
	validate, _ = standard_data(validate, mean, std_deviation)

	X_validate = build_design_matrix(validate)

	prob = probability(X_validate, thetas)
	index = house_index(prob)

	house = np.array([HOUSES[i] for i in index])

	accuracy = np.mean(house == validate_houses)
	print(f"Validation accuracy: {accuracy * 100:.2f}%")



	# Create file and put training variables inside 
	print("Saving trained parameters to file...")
	create_file(thetas, mean, std_deviation, FEATURES, HOUSES, filename="models/trained_params.csv")

	# # Visualisation --------
	# visualise(raw_datas, X, theta)

	print("End of training.")
	return

if __name__ == "__main__":
	main()