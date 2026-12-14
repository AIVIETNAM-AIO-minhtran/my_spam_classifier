from pathlib import Path 
import pandas as pd
from spam_classifier.dataset import (load_email_from_enron, load_email_from_ling_spam,
                                     load_email_from_spamassassin, split_emails)
from spam_classifier.preprocessing import Preprocessor
from spam_classifier.filters import AlwaysNotSpamFilter, WordScoreFilter, NaiveBayesFilter
from spam_classifier.evaluation import Evaluator

SEEDS = [1,2,3,4,5]
SCENARIOS = {
    "enron":["enron"],
    "spamassassin":["spamassassin"],
    "ling_spam":["ling_spam"],
    "enron_spamassassin":["enron","spamassassin"],
    "enron_ling_spam": ["enron","ling_spam"],
    "ling_spam_spamassassin":["ling_spam","spamassassin"]
}

def build_filters():
    """Fresh so nothing carry between run"""
    keep_all = Preprocessor([])
    filters = {"AlwaysNotSpam":AlwaysNotSpamFilter(),
               "WordScoreFilter": WordScoreFilter(keep_all, min_count=2),
               "NaiveBayesFilter":NaiveBayesFilter(keep_all, min_count = 2)
    }
    return filters

def run_scenario(train_corpora, splits, corpora):
    "train every filter on each scenario and test on 3 datasets"
    #train sets is the list of 80% training data of 3 datasets 
    train = []
    test_sets = {}
    for name in train_corpora:
        train += splits[name][0]
        test_sets[name]= splits[name][1]
    for name in corpora:
        if name not in train_corpora:
            test_sets[name] = corpora[name]
 
    rows = []
    for filter_name, filter in build_filters().items():
        if isinstance(filter,AlwaysNotSpamFilter):
            filter.fit()
        else:
            filter.fit(train)
        for test_set_name, test_set in test_sets.items():
            metrics = Evaluator(test_set).evaluate(filter)
            row= {"filter":filter_name, "train":train_corpora, "test":"".join(test_set_name)}
            row.update(metrics)
            rows.append(row)
    return rows

def main():
    corpora = {
        "enron": load_email_from_enron("data/raw/enron_spam_data.csv"),
        "spamassassin": load_email_from_spamassassin(),
        "ling_spam": load_email_from_ling_spam("data/raw/ling_spam_data.csv"),
    }

    all_rows = []
    for seed in SEEDS:
        splits = {
            "enron":split_emails(corpora["enron"],seed=seed),
            "spamassassin":split_emails(corpora["spamassassin"],seed=seed),
            "ling_spam":split_emails(corpora["ling_spam"],seed=seed)
        }
        for scenario_name, scenario in SCENARIOS.items():
            for row in run_scenario(train_corpora=scenario, splits = splits, corpora = corpora):
                with_seed_row ={"scenario":"_".join(scenario),"seed":seed}
                with_seed_row.update(row) 
                all_rows.append(with_seed_row)

    Path("results").mkdir(exist_ok=True)
    pd.DataFrame(all_rows).to_csv("results/results.csv",index = False)
    print("Save result sucessfully")

if __name__=="__main__":
    main()