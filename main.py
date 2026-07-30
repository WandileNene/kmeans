import csv      # used to read and write CSV files
import pandas as pd  # used for data manipulation and analysis
import matplotlib.pyplot as plt  # Matplotlib is used to plot graphs and visualizations
from sklearn.cluster import KMeans # KMeans is a clustering algorithm used to 
                                   # group data points into clusters based on their features
from sklearn.preprocessing import StandardScaler # StandardScaler standardize data before clustering

df = pd.read_csv("monthly_finances.csv")  # Read the CSV file into a pandas DataFrame
df = df.drop("ID", axis=1)  # Drop the "ID" column from the DataFrame as it is not needed for clustering

x = df[["Monthly_Income", "Monthly_Savings"]]  # Select the features that will be used for clustering
print("Printing on the main branch")  # Print the selected features to the console
print("Wandile Nene")  # Print the selected features to the console
print(x, "Added new printline on feature-report branch")  # Print the selected features to the console

scaler = StandardScaler() # Create a StandardScaler object
x_scaled = scaler.fit_transform(x)  # Calculates the mean and standard deviation
                                    # then transforms the data to have a mean of 0 and a standard deviation of 1
print(x_scaled)  # Print the scaled features to the console

# Elbow method to determine the optimal number of clusters
inertia = []  # Create an empty list to store the inertia values for different numbers of clusters

for k in range(1,8):
    model = KMeans(n_clusters=k, random_state=42, n_init=10)  # Create a KMeans model with k clusters
                                                              # Run the solution 10 times and keep the best solution
    model.fit(x_scaled)  # Train the model using standardized data
    inertia.append(model.inertia_)  # Save the inertia (within-cluster sum of squares)

plt.plot(range(1,8), inertia, marker='o')  # Plot the inertia values against the number of clusters
plt.xlabel("Number of Clusters (k)")  # Label the x-axis
plt.ylabel("Inertia")  # Label the y-axis
plt.title("Elbow Method for Optimal k")  # Set the title of the plot
plt.show()  # Display the plot

customer_profiling = KMeans(n_clusters=3, random_state=42, n_init=10)  # Create a KMeans model with 3 clusters
customer_profiling.fit(x_scaled)  # Train the model using standardized data

# Add the cluster number for each customer to the dataset
df["Cluster"] = customer_profiling.labels_
# Display the updated dataset
print(df)

# The centroids are currently standardized.
# Convert them back to the original Income and Savings values.
centroids = scaler.inverse_transform(customer_profiling.cluster_centers_)

# ==========================
# Scatter Plot (Income vs Spending)
# ==========================

plt.scatter(
    df["Monthly_Income"],
    df["Monthly_Spending"],
    c=df["Cluster"]       # Colour each customer according to their cluster
)

# Plot the cluster centroids
plt.scatter(
    centroids[:, 0],      # Income coordinate
    centroids[:, 1],      # Savings coordinate
    marker="X",
    s=250
)

plt.xlabel("Monthly Income")
plt.ylabel("Monthly Spending")
plt.title("Customer Segments")

plt.show()

# ==========================
# Scatter Plot (Income vs Savings)
# ==========================

plt.figure(figsize=(8, 6))

# Plot customers
plt.scatter(
    df["Monthly_Income"],
    df["Monthly_Savings"],
    c=df["Cluster"]
)

# Plot cluster centroids
plt.scatter(
    centroids[:, 0],
    centroids[:, 1],
    marker="X",
    s=250,
    color="red",
    label="Centroids"
)

plt.xlabel("Monthly Income")
plt.ylabel("Monthly Savings")
plt.title("Customer Savings by Income")

plt.legend()

plt.show()

# ==========================
# Cluster Summary
# ==========================

# Calculate the average values for each cluster
summary = df.groupby("Cluster").mean()

print(summary)


# ==========================
# Give Clusters Meaningful Names
# ==========================

# Assign business-friendly names to each cluster
cluster_names = {
    0: "Young High Savers",
    1: "High Income Premium Customers",
    2: "Moderate Income Regular Customers"
}

# Replace cluster numbers with descriptive names
df["Customer_Segment"] = df["Cluster"].map(cluster_names)

# Count how many customers belong to each segment
print(df["Customer_Segment"].value_counts())


# ==========================
# Rename the Customer Segments
# ==========================

# Update the cluster names after reviewing the summary statistics
cluster_names = {
    0: "Moderate Income Regular Customers",
    1: "High Income Premium Customers",
    2: "High Savers"
}

# Apply the new names
df["Customer_Segment"] = df["Cluster"].map(cluster_names)

# Display the average values for each customer segment
summary = df.groupby("Customer_Segment").mean(numeric_only=True)

print(summary)


# ==========================
# Final Cluster Visualization
# ==========================

plt.figure(figsize=(8, 6))

plt.scatter(
    df["Monthly_Income"],
    df["Monthly_Savings"],
    c=df["Cluster"]
)

plt.scatter(
    centroids[:, 0],
    centroids[:, 1],
    marker="X",
    s=250,
    color="red",
    label="Centroids"
)

plt.xlabel("Monthly Income")
plt.ylabel("Monthly Savings")
plt.title("Customer Savings by Income")

plt.legend()

plt.show()
