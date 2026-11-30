import sys
import pandas as pd
from parsing import load_csv, extract_datas_from_csv, extract_trained_params_from_csv, mean_datas, standard_data, HOUSES
from calcul import build_design_matrix, probability, house_index

HOUSE_CSV_PATH = "models/houses.csv"

def check_house_csv(path, datas_index):
	houses_csv = load_csv(path)
	if houses_csv is None or houses_csv.empty:
		print("No final dataset found")
		return False
	expected_index = ['Index', 'Hogwarts House']
	if houses_csv.columns.tolist() != expected_index :
		print("Error: Houses csv files does not contains expected index")
		return False
	if not houses_csv["Hogwarts House"].isin(HOUSES).all():
		print("Error: values incorrect in Hogwarts House columns")
		return False

	if houses_csv["Index"].tolist() != datas_index.tolist():
		print("Error: index not the sames")
		return False
	return True

def main():

	if len(sys.argv) != 3:
		print("Error, wrong number of arguments, may enter the dataset path and trained parameters file path as arguments")
		return 1
	
	raw_datas, _, datas_index = extract_datas_from_csv(sys.argv[1])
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

	params.to_csv(HOUSE_CSV_PATH, index=False)

	if not check_house_csv(HOUSE_CSV_PATH, datas_index):
		print("Error with house.csv, file's only create to be supervised, do not trust it.")
		sys.exit(1)
	print(f"Prediction End successfuly, may find all datas at {HOUSE_CSV_PATH}")

	return

if __name__ == "__main__":
	main()