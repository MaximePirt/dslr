import sys
import pandas as pd
from sklearn.metrics import accuracy_score




def main():

	evaluated_program = pd.read_csv(sys.argv[1]).set_index("Index")
	truth = pd.read_csv(sys.argv[2]).set_index("Index")

	evaluated_prediction = evaluated_program["Hogwarts House"]
	truth_prediction = truth.loc[evaluated_prediction.index, "Hogwarts House"]

	print(f"accuracy: {accuracy_score(truth_prediction, evaluated_prediction) * 100:.2f}%")

if __name__ == "__main__":
	main()