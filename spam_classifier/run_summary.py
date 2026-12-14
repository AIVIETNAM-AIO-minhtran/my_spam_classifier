import pandas as pd

METRICS = ["accuracy", "precision", "recall", "f1", "fpr"]
GROUPS = ["scenario", "filter", "test"]

def main():
    df = pd.read_csv("results/results.csv")
    # #STEP 1: sanity check 
    # # num of rows, 
    # # num of experiment per seed,
    # # num of missing value, 
    # # score in valid range, 
    # # the number of emails in a test set 
    # # already know value of always not spam
    # print(df.shape)
    # print("______________")
    # print(df.groupby(GROUPS).size().unique())
    # print("______________")
    # print(df.isna().sum())
    # print("______________")
    # print(df[METRICS].min())
    # print("______________")
    # print(df[METRICS].max())
    # print("______________")
    # ans= df[df["filter"]=="AlwaysNotSpam"]
    # print(ans[["precision","recall","f1","fpr"]].max())

    #STEP 2: calculate mean + standard deviation between seeds 
    summary = df.groupby(GROUPS)[METRICS].agg(["mean","std"])

    #STEP 3: flatten the column names after using agg
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]

    #STEP 4: move the group name back into columns 
    summary = summary.reset_index()
    summary.to_csv("results/summary_results.csv",index=False)
    print(summary.head())

    #STEP 5: make a grid to compare with each filter
    #for word score
    df_nb = df[df["filter"]=="WordScoreFilter"]
    grid = df_nb.pivot_table(index = "scenario", columns= "test", values=["f1","fpr"], aggfunc="mean")
    print(grid.round(3))  
    
    #for naive bayes
    df_nb = df[df["filter"]=="NaiveBayesFilter"]
    grid = df_nb.pivot_table(index = "scenario", columns= "test", values=["f1","fpr"], aggfunc="mean")
    print(grid.round(3))


if __name__=="__main__":
    main()


    