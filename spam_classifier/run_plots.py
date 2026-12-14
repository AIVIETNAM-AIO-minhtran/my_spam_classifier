from pathlib import Path
import matplotlib.pyplot as plt 
import pandas as pd

TEST_SETS = ["enron","spamassassin", "ling_spam"]
SCENARIOS = ["enron","spamassassin", "ling_spam", "enron_spamassassin", "enron_ling_spam", "ling_spam_spamassassin"]
FILTERS = ["WordScoreFilter","NaiveBayesFilter"]
METRICS = ["f1", "fpr"]

def make_grid(df,filter_name,metric,stat):
    "one grid of rows train on, column test on with values being mean of metrics"
    df_f = df[df["filter"]==filter_name]
    grid = df_f.pivot_table(index = "scenario", columns = "test", values=metric, aggfunc = stat)
    return grid.reindex(index = SCENARIOS, columns = TEST_SETS)
#reindex because grid organize by alphabetically so single and pool training are mixed together
#so there will be no diagonal 

def plot_heat_map(mean,std,title):
    fig, ax = plt.subplots(figsize=(8,6))
    image = ax.imshow(mean.values, cmap="Blues", vmin = 0, vmax = 1, aspect = "auto")
    fig.colorbar(image,ax=ax)
    ax.set_xticks(range(len(mean.columns)),labels = mean.columns)
    ax.set_yticks(range(len(mean.index)),labels = mean.index)
    ax.set_xlabel("Test on")
    ax.set_ylabel("Train on")
    ax.set_title(title)
    for i in range(len(mean.columns)):
        for j in range (len(mean.index)):
            value = mean.iloc[j,i]
            st_d = std.iloc[j,i]  
            color = "white" if value>0.5 else "black"
            ax.text(i,j,f"{value:.3f}\n±{st_d:.3f}",ha = "center", va = "center",color=color)
    fig.tight_layout()
    return fig 

def main():
    out_dir = Path("results/figures")
    out_dir.mkdir(parents = True, exist_ok = True)
    df = pd.read_csv("results/results.csv")
    for filter in FILTERS:
        for metric in METRICS:
            mean = make_grid(df,filter,metric,stat = "mean")
            std = make_grid(df,filter,metric,stat = "std")
            fig = plot_heat_map(mean,std,title = f"{filter} {metric}")
            path = out_dir/f"{metric}_{filter}"
            fig.savefig(path,dpi = 150)
            plt.close(fig)
            print("Saved", path)

if __name__=="__main__":
    main()