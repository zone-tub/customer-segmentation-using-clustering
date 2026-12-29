# Customer Segmentation Using Clustering

This project groups mall customers based on their age, annual income and spending score. It uses K-Means, an unsupervised machine learning algorithm, to find customers with similar patterns.

The goal is to understand the different types of customers and give each group a simple description based on its average spending score.

## Dataset

The project downloads the Mall Customers dataset automatically from a public GitHub-hosted CSV file whenever the script runs. There is no need to download or upload the dataset manually.

The dataset includes customer ID, gender, age, annual income and spending score. The script saves a local copy at `dataset/Mall_Customers.csv`.

## What the project does

The script in `src/segment_customers.py`:

- Downloads and loads the dataset using Pandas.
- Checks the required columns, removes duplicate rows and handles invalid or missing feature values.
- Uses age, annual income and spending score for clustering.
- Standardizes the selected features so they are on a comparable scale.
- Uses the Elbow Method to calculate inertia for different cluster counts.
- Applies K-Means with three clusters.
- Names the resulting groups Low Spenders, Medium Spenders and High Spenders based on each cluster's average spending score.
- Creates customer segment charts and an Elbow Method chart.
- Saves the segmented customer data, segment profiles and evaluation metric.

The segment names are assigned after clustering. K-Means itself does not know what a low or high spender is; it only groups customers with similar measurements.

## Libraries used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## Project structure

```text
customer-segmentation-using-clustering/
├── dataset/
│   └── Mall_Customers.csv
├── src/
│   └── segment_customers.py
├── output/
│   ├── customer_segments.csv
│   ├── segment_profiles.csv
│   └── metrics.json
├── visualizations/
│   ├── customer_segments.png
│   ├── age_spending_segments.png
│   └── elbow_method.png
├── .github/
│   └── workflows/
│       └── run-segmentation.yml
├── requirements.txt
├── .gitignore
└── README.md
```

## How to run

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the script from the project root:

```bash
python src/segment_customers.py
```

The script downloads the dataset and creates the output and visualization folders if needed.

The same process can be started from the **Actions** tab on GitHub using the workflow named **Run customer segmentation**. It also runs automatically when the main script, dependencies or workflow are changed.

## Output files

- `dataset/Mall_Customers.csv` – downloaded dataset.
- `output/customer_segments.csv` – customer records with their cluster and segment name.
- `output/segment_profiles.csv` – customer count and average values for each segment.
- `output/metrics.json` – number of records, cluster count, silhouette score and segment sizes.
- `visualizations/customer_segments.png` – income versus spending score, coloured by cluster.
- `visualizations/age_spending_segments.png` – age versus spending score, coloured by segment.
- `visualizations/elbow_method.png` – inertia values for different cluster counts.

## Evaluation

The silhouette score gives an indication of how well the clusters are separated. A higher score generally means customers are closer to their own cluster than to other clusters.

This project is intended as a learning exercise. The segment names are simple descriptions based on spending scores, not verified measures of a customer's overall value.
