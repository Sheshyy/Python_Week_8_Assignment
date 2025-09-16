#importing libraries 
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Task 1
# Load the dataset
df=pd.read_csv("Iris.csv")
# Display the first 5 rows
print(df.head())
# Checking Structure
print(df.info())
# Checking for missing values
print(df.isnull().sum())

# Task 2
# Basic statistics
print(df.describe())
print("Median values:")
print(df.median(numeric_only=True))
# Grouping by Species
grouped = df.groupby("Species").mean(numeric_only=True)
print(grouped) 
 
 # Task 3
 # Line plot- First 20 samples of Sepal Length
plt.plot(df["SepalLengthCm"][:20], marker="o", linestyle="-", color="green")
plt.xlabel("Sample Index (first 20)")
plt.ylabel("Sepal Length (cm)")
plt.title("Line Chart of Sepal Length (first 20 samples)")
plt.savefig("line_chart.png") 

# Findings for Line Chart
print("\nLine Chart Findings:")
print("- Sepal length ranges roughly from 4.5 cm to 7 cm among the first 20 samples.")
print("- No clear trend is visible, showing natural variation across flowers.")

# Bar Chart - Average Sepal Length per Species
species_means = df.groupby("Species")["SepalLengthCm"].mean()
plt.bar(species_means.index, species_means.values, color=["green", "orange", "blue"])
plt.xlabel("Species")
plt.ylabel("Average Sepal Length (cm)")
plt.title("Bar Chart of Average Sepal Length by Species")
plt.savefig("bar_chart.png")  

# Findings for Bar Chart
print("\nBar Chart Findings:")
print("- Setosa has the smallest average sepal length.")
print("- Virginica has the largest average sepal length, with Versicolor in between.")

# Histogram of Sepal Length
plt.hist(df["SepalLengthCm"], bins=20, color="purple", edgecolor="black")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.title("Histogram of Sepal Length")
plt.savefig("histogram.png")  

# Findings for Histogram
print("\nHistogram Findings:")
print("- Most flowers have sepal lengths between 5 and 6 cm.")
print("- Very few flowers are below 5 cm or above 7 cm.")
print("- The distribution is slightly right-skewed.")

# Scatter Plot: Sepal Length vs Petal Length
plt.scatter(df["SepalLengthCm"], df["PetalLengthCm"], color="red", alpha=0.6)
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.title("Scatter Plot of Sepal Length vs Petal Length")
plt.savefig("scatterplot.png")  # saves the chart

# Findings for Scatter Plot
print("\nScatter Plot Findings:")
print("- Positive relationship: longer sepals often mean longer petals.")
print("- Setosa clusters bottom-left (small sepals/petals).")
print("- Virginica clusters top-right (large sepals/petals).")
print("- Versicolor lies in between, showing species separation.")





