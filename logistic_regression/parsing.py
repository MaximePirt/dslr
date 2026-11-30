from pathlib import Path
import pandas as pd
import numpy as np
from calcul import calc_std_deviation


FEATURES = ['Astronomy', 'Herbology', 'Divination', 'Muggle Studies', 'Ancient Runes', 'History of Magic', 'Transfiguration', 'Potions', 'Charms', 'Flying']
EXPECTED_SHAPE = (4 , 11) # (HOUSES, FEATURES + BIAS)

def parse_input(arg: str):
	"""
		Check if input is a number else return -1
		Input - str -> string input
		Output -> int : mileage if valid, -1 if not valid
	"""
	try:
		value = int(arg)
		if value < 0:
			raise ValueError
	except ValueError:
		print("Error validating input : not a mileage")
		return -1
		
	return value


def extract_trained_params_from_csv(trained_params_path: str):
	'''
		Loads the trained model CSV (written by create_file) and checks if it is valid.

		Input : 	trained_params_path - path to the trained params CSV
		Output :	houses, features, mean, std_deviation, theta
					(theta shape : (n_houses, 1 + n_features), column 0 = bias)
					5 x None if the file is missing or invalid
	'''
	trained_params = load_csv(trained_params_path)
	if trained_params is None or trained_params.empty:
		print("No trained parameters found. Please ensure the file is present and not empty.")
		return None, None, None, None, None
	# Set the index to the "Name" column and extract mean, std_deviation, houses, and features	
	try:
		trained_params = trained_params.set_index("Name").astype(float)
		houses = trained_params.index[:-2]  # Exclude "mean" and "std_deviation" rows
		features = trained_params.columns[1:]  # Exclude "bias" column
		mean = trained_params.loc["mean"].drop("bias")
		std_deviation = trained_params.loc["std_deviation"].drop("bias")
		theta = trained_params.loc[houses].values  # Extract theta values for each house
	except (KeyError, ValueError) as e:
		print("Error, trained parameters files is malformed: ", e)
		return None, None, None, None, None


	if list(features) != FEATURES:
		print("Error: datas features does not match with training features")
		return None, None, None, None, None
	if theta.shape != EXPECTED_SHAPE:
		print("Error: thetas parameters is not correctly shaped")
		return None, None, None, None, None
	if not (np.isfinite(theta).all() and np.isfinite(mean).all() and np.isfinite(std_deviation).all()):
		print("Error: trained params are not finite")
		return None, None, None, None, None
	if (std_deviation == 0).any():
		print("Error: a standard deviation variable in trained params is equal to 0")
		return None, None, None, None, None

	return houses, features, mean, std_deviation, theta


def extract_datas_from_csv(data_path: str):
	"""
		Extract datas from a CSV file containing dataset.
		Args:
			data_path (str): Path to the CSV file containing dataset.
		Returns:
			pd.DataFrame: A DataFrame containing the dataset if successful, None otherwise.
	"""
	datas = load_csv(data_path)
	if datas is None or datas.empty:
		print("No dataset found. Please ensure the data file is present and not empty.")
		return None, None, None
	try :
		houses = datas["Hogwarts House"]
		index = datas["Index"]
		datas = datas[FEATURES]
	except KeyError as e:
		print("Error while working on datase :", e)
		return None, None, None
	return datas, houses, index

def standard_data(data, mean, std_deviation=None):
	'''
		This function is here to standardise data from Dataset.
		Standardisation take standard deviation and dataset mean to modify data
		a data superior to mean will be set to positive, and a data inferior will be negative
		Standardisation differ from normalisation because it keeps standard_deviation in datas

		Input : 	data - dataset
		Output :	data - Modified dataset
					mean
					std_deviation
	'''
	if std_deviation is None:
		std_deviation = calc_std_deviation(data.values, mean)

	data = (data - mean) / std_deviation 
	
	return data, std_deviation

def unstandard_data(theta, mean, std_deviation):
	'''
		This function is here to unstandardise thetas from Dataset.

		Input : 	theta - thetas
					mean
					std_deviation
		Output :	theta - Modified thetas
	'''
	tmp_theta = theta.copy()
	tmp_theta[0] = theta[0] - (theta[1] * mean / std_deviation)
	tmp_theta[1] = theta[1] / std_deviation
	theta = tmp_theta
	return theta

def load_csv(path: str) -> pd.DataFrame:
	''' 
		Load a file from path, and return infos into Datafram
		input : path - filename to open, which need to be a csv
		output : Dataframe with csv informations
		'''
	try:
		if not path.endswith("csv"):
			raise TypeError("Error, file isn't in csv format")
		data = pd.read_csv(path)
		print("Loading dataset of dimensions", data.shape)
		return data
	except Exception:
		return None


def create_file(theta, mean, std_deviation, features, houses, filename="models/trained_params.csv"):
	'''
		Saves the trained model (weights + standardisation params) into a CSV file.
		One row per house (One-vs-Rest classifier), plus two extra rows "mean" and
		"std_deviation" needed by logreg_predict to standardise new data the same way.
		Column "bias" of these two rows is NaN (no mean/std for the bias term).

		Input : 	theta - weights, shape (len(houses), 1 + len(features))
					mean - pd.Series of feature means, shape (len(features),)
					std_deviation - feature standard deviations, shape (len(features),)
					features - list of feature names (CSV columns after "bias")
					houses - list of house names (CSV row labels)
					filename - output path, parent folder created if missing
						(default : models/trained_params.csv)
		Output :	None - writes the file, prints an error message on failure
	'''
	path = Path(filename)

	try:
		path.parent.mkdir(parents=True, exist_ok=True)
		columns = ["bias"] + list(features)
		params = pd.DataFrame(theta, columns=columns, index=houses)
		params.loc["mean"] = np.concatenate(([np.nan], mean.values))
		params.loc["std_deviation"] = np.concatenate(([np.nan], std_deviation))

		params.to_csv(path, index=True, index_label="Name")

		df = pd.read_csv(path)
		print(f"Model parameters saved to {path}.")
		print(df)
	except Exception as e:
		print(f"Error creating model parameters in {path} : {e}")
	return

def mean_datas(datas, mean=None):
	'''
		This function is here to calculate mean of dataset.
		Mean is used to standardise data
		It also fill NaN values with mean value of the dataset

		Input : 	datas - dataset
		Output :	datas - Modified dataset
					mean
	'''
	if mean is None:
		mean = datas.sum() / datas.count()

	datas = datas.fillna(mean)

	return datas, mean

HOUSES = ["Ravenclaw", "Hufflepuff", "Gryffindor", "Slytherin"]

def house_binary(datas):
	'''
		Converts the house labels into a one-hot encoded matrix.
		Each column corresponds to one house (in the order of HOUSES) and contains
		1.0 if the student belongs to that house, else 0.0.
		Each column is the target vector y of one binary classifier (One-vs-Rest).

		Input : 	datas - Series of house names, shape (m,)
		Output :	numpy array of floats, shape (m, len(HOUSES)) - one column per house
	'''
	binary = pd.DataFrame()
	for house in HOUSES:
		binary[house] = (datas == house).astype(float)
	
	return np.array(binary)