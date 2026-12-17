import sys
import pandas as pd
from sklearn.metrics import accuracy_score




def main():
	"""
		Compare a predictions file against a ground-truth file and print the accuracy.
		Rows are matched on the "Index" column, so the order of rows does not matter.
		Input :		sys.argv[1] : CSV of predictions (columns "Index", "Hogwarts House")
					sys.argv[2] : CSV of true labels (columns "Index", "Hogwarts House")
		Output :	prints the accuracy as a percentage (2 decimals)
	"""
	if len(sys.argv) != 3:
		print("Error, wrong number of arguments, may enter the models house path and truth dataset file path as arguments")
		return 1
	try:
		evaluated_program = pd.read_csv(sys.argv[1]).set_index("Index")
		truth = pd.read_csv(sys.argv[2]).set_index("Index")

		evaluated_prediction = evaluated_program["Hogwarts House"]
		truth_prediction = truth.loc[evaluated_prediction.index, "Hogwarts House"]

		print(f"accuracy: {accuracy_score(truth_prediction, evaluated_prediction) * 100:.2f}%")
	except:
		print("Error while checking ai accuracy")	
	return

if __name__ == "__main__":
	main()