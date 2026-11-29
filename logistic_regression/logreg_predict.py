import sys
import pandas as pd
from parsing import extract_datas_from_csv, extract_trained_params_from_csv, mean_datas, standard_data
from calcul import build_design_matrix, probability, house_index

def main():

	if len(sys.argv) != 3:
		print("Error, wrong number of arguments, may enter the dataset path and trained parameters file path as arguments")
		return 1
	
	raw_datas, _, _, datas_index = extract_datas_from_csv(sys.argv[1])
	if raw_datas is None or datas_index is None:
		print("Error, dataset is empty or not found")
		return 1
	houses, features, mean, std_deviation, theta = extract_trained_params_from_csv(sys.argv[2])
	if mean is None or std_deviation is None or houses is None or features is None or theta is None:
		print("Error, trained parameters file is empty or not found")
		return 1

	test = raw_datas.copy()
	test, mean = mean_datas(test, mean)
	test, std_deviation = standard_data(test, mean, std_deviation)

	X = build_design_matrix(test)
	prob = probability(X, theta)
	res_house = house_index(prob)
	house = [houses[i] for i in res_house]
	columns = ['Index', 'Hogwarts House']

	params = pd.DataFrame({'Index': datas_index, 'Hogwarts House': house})

	params.to_csv("houses.csv", index=False)


	return

if __name__ == "__main__":
	main()