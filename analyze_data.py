
# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Set plot style
sns.set(style="whitegrid")

# ------------------------------------------------------------
# Task 1: Load and Explore the Dataset
# ------------------------------------------------------------
print("Loading dataset...")

try:
    # Load the Iris dataset
    iris = load_iris(as_frame=True)
    df = iris.frame  # Convert to pandas DataFrame
    df['species'] = iris.target_names[iris.target]  # Add species names

    print("\n✅ Dataset loaded successfully!")
    print("\nFirst 5 rows:")
    print(df.head())

except FileNotFoundError:
    print("❌ Error: File not found. Please check the path.")
except Exception as e:
    print(f"❌ Error occurred: {e}")

# Explore structure
print("\nDataset Info:")
print(df.info())

# Check for missing values
print("\nMissing Values:")
print(df.isnull().sum())

# (For this dataset there are none, but if there were:)
df = df.dropna()

# ------------------------------------------------------------
# Task 2: Basic Data Analysis
# ------------------------------------------------------------

print("\nBasic Statistics:")
print(df.describe())

# Group by species and calculate mean of numeric columns
group_means = df.groupby('species').mean(numeric_only=True)
print("\nMean values per species:")
print(group_means)

# Example Finding
print("\nObservation: Setosa species generally have smaller sepal and petal sizes compared to Virginica.")

# ------------------------------------------------------------
# Task 3: Data Visualization
# ------------------------------------------------------------

# 1. Line Chart - Trend of Petal Length (simulating index as time)
plt.figure(figsize=(8,5))
plt.plot(df.index, df['petal length (cm)'], color='blue')
plt.title('Trend of Petal Length over Observations')
plt.xlabel('Observation Index')
plt.ylabel('Petal Length (cm)')
plt.grid(True)
plt.show()

# 2. Bar Chart - Average Petal Length per Species
plt.figure(figsize=(7,5))
sns.barplot(x=group_means.index, y=group_means['petal length (cm)'], palette='viridis')
plt.title('Average Petal Length per Species')
plt.xlabel('Species')
plt.ylabel('Petal Length (cm)')
plt.show()

# 3. Histogram - Distribution of Sepal Width
plt.figure(figsize=(7,5))
plt.hist(df['sepal width (cm)'], bins=15, color='orange', edgecolor='black')
plt.title('Distribution of Sepal Width')
plt.xlabel('Sepal Width (cm)')
plt.ylabel('Frequency')
plt.show()

# 4. Scatter Plot - Sepal Length vs Petal Length
plt.figure(figsize=(7,5))
sns.scatterplot(data=df, x='sepal length (cm)', y='petal length (cm)', hue='species', palette='deep')
plt.title('Sepal Length vs Petal Length')
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend(title='Species')
plt.show()

print("\n✅ Analysis and Visualization Complete!")

# ------------------------------------------------------------
# Findings / Observations
# ------------------------------------------------------------
"""
Findings:
1. Setosa flowers tend to have shorter petals and sepals than other species.
2. Virginica species have the largest petals on average.
3. The scatter plot shows a strong positive relationship between petal length and sepal length.
4. The sepal width distribution is approximately normal, with most values around 3 cm.
"""
