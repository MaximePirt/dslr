import sys
from parsing import extract_datas_from_csv, extract_trained_params_from_csv
from calcul import mean_datas, standard_data

def main():

	if len(sys.argv) != 3:
		print("Error, wrong number of arguments, may enter the dataset path and trained parameters file path as arguments")
		return 1
	
	raw_datas, _, _ = extract_datas_from_csv(sys.argv[1])
	if raw_datas is None:
		print("Error, dataset is empty or not found")
		return 1
	houses, features, mean, std_deviation = extract_trained_params_from_csv(sys.argv[2])
	if mean is None or std_deviation is None or houses is None or features is None:
		print("Error, trained parameters file is empty or not found")
		return 1
	print("Dataset and trained parameters loaded successfully.")
	print("Dataset shape:", raw_datas.shape)
	print("Trained parameters shape:", mean.shape)
	print("Houses:", houses)
	print("Features:", features)
	print("Mean:", mean)
	print("Standard Deviation:", std_deviation)
	print("All data loaded successfully. Ready for prediction.")





	return

if __name__ == "__main__":
	main()