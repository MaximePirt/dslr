import sys
from pathlib import Path
import matplotlib.pyplot as plt
from load_csv import load
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from toolkit.toolkit import mean_calcul, std_calcul, get_pairs  # noqa: E402


def standardise_data(data):
	'''Standardise the data to have a mean of 0 and a standard deviation of 1'''
	mean = mean_calcul(data, len(data))
	std_dev = std_calcul(data, len(data), mean)
	return [(x - mean) / std_dev for x in data]

def ft_correlation(col_a, col_b):
	'''Calculate the correlation coefficient between two lists of data'''
	if len(col_a) != len(col_b):
		raise ValueError("Lists must be of the same length")
	ca, cb = standardise_data(col_a), standardise_data(col_b)

	covariance = sum(x * y for x, y in zip(ca, cb)) / len(ca)
	return covariance

def main():
	try:
		if len(sys.argv) != 2:
			print("Error, wrong number of arguments, may enter the dataset path as arguments")
			return 1
		datas = load(sys.argv[1])
		if datas is None:
			print("Error, dataset not loaded")
			return -1
		print("Datasets loaded")

		courses = datas.select_dtypes(include="number").columns.drop("Index")

		best = (None, None, 0)
		for i in range(len(courses)):
			for j in range(i + 1, len(courses)):
				a, b = get_pairs(datas[courses[i]], datas[courses[j]])
				r = ft_correlation(a, b)
				if abs(r) > abs(best[2]):
					best = (courses[i], courses[j], r)

		c1, c2, r = best
		print(f"Most similar features: {c1} / {c2} (r = {r:.4f})")

		a, b = get_pairs(datas[c1], datas[c2])
		plt.scatter(a, b, s=10)
		plt.xlabel(c1)
		plt.ylabel(c2)
		plt.title(f"{c1} vs {c2}")
		plt.show()
	except:
		print("Error")
		return -1
	return


if __name__ == "__main__":
	main()
