import numpy as np
import matplotlib.pyplot as plt
import sys
from pathlib import Path
from parsing import standard_data, create_file, unstandard_data, extract_datas_from_csv, mean_datas
from calcul import training, calc_linear, build_design_matrix


def main():
	""" 
		Main program function
		It takes the dataset, standardise it, then train thetas using linear regression
		After training, it unstandardise thetas and save them into a csv file
	"""
	if not len(sys.argv) == 2:
		print("Error, wrong number of arguments, may enter the dataset path as argument")
		return 1
	raw_datas, houses, features = extract_datas_from_csv(sys.argv[1])
	if raw_datas is None or houses is None or features is None:
		print("Error, dataset is empty or not found")
		return 1

	datas = raw_datas.copy()
	train, validate = datas[:int(len(datas) * 0.8)], datas[int(len(datas) * 0.8):]
	train_houses, validate_houses = houses[:int(len(houses) * 0.8)], houses[int(len(houses) * 0.8):]

	train, mean = mean_datas(train)

	print("Training on dataset...")
	# print("Train :", train)
	train, std_deviation = standard_data(train, mean)
	print("Standard deviation :", std_deviation)
	print("Standardised dataset :", train)
	# print("Train :", train)
	

	# theta = np.array([0, 0])
	# theta = training(datas, theta)
	# if theta is None:
	# 	return 1

	# theta = unstandard_data(theta, mean, std_deviation)

	# X = build_design_matrix(raw_datas.km)

	# Create file and put training variables inside 
	# create_file(theta)

	# # Visualisation --------
	# visualise(raw_datas, X, theta)

	print("End of training.")
	return

if __name__ == "__main__":
	main()