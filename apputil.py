from sklearn.cluster import KMeans
import seaborn
import pandas as pd
from time import time
import numpy as np


def kmeans(X,k):
    # X is a 2D array of shape (n_samples, n_features)
    model = KMeans(n_clusters=k)
    model.fit(X)
    # Return the cluster centroids and labels
    centroid=model.cluster_centers_
    labels=model.predict(X)
    return centroid, labels

# Load the diamonds dataset and select only numeric columns
df=seaborn.load_dataset("diamonds")
df.head(5)
num_df=df.select_dtypes(include='number')
num_df.head(5)

global_var=num_df
 
def kmeans_diamonds(n,k):
    # Select the first n rows of the global variable and convert to a numpy array
    global global_var
    X=global_var.iloc[0:n]
    array=X.to_numpy()
    # Call the kmeans function with the array and k
    return kmeans(array,k)



def kmeans_timer(n,k, n_iter=5):
   # Measure the time taken to run kmeans_diamonds n_iter times and return the average time
   times=[]
   # Run kmeans_diamonds n_iter times and record the time taken for each run
   for i in range(n_iter):
     start = time()
     kmeans_diamonds(n,k)
     t = time() - start
     times.append(t) 
   cal_avg_time= sum(times)/len(times)
   # Return the average time taken
   return cal_avg_time