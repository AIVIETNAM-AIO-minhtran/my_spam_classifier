from spam_classifier.dataset import load_email_from_enron, load_email_from_ling_spam, remove_duplicate_emails, split_emails
from spam_classifier.preprocessing import Preprocessor
from spam_classifier.filters import AlwaysNotSpam,WordScoreFilter,NaiveBayesFilter
from spam_classifier.evaluation import Evaluator

#Load, clean, split emails
enron_emails = load_email_from_enron("data/raw/enron_spam_data.csv")
enron_cleaned_emails = remove_duplicate_emails(enron_emails)
train,test_enron = split_emails(enron_cleaned_emails)

ling_spam_emails = load_email_from_ling_spam("data/raw/ling_spam_data.csv")
# print(f"""Number of emails before remove: {len(emails)}
#           Number of emails after remove {len(cleaned_emails)}
#           Number of train emails: {len(train)}
#           Number of test emails: {len(test)}""")

keep_all = Preprocessor([])

filters = {"AlwaysNotSpam":AlwaysNotSpam(),
               "WordScoreFilter": WordScoreFilter(keep_all, min_count=2),
               "NaiveBayesFilter":NaiveBayesFilter(keep_all, min_count = 2)
}

#Evaluate email outputs
evaluators = {"enron_evaluator":Evaluator(test_enron),
              "ling_spam_evaluator":Evaluator(ling_spam_emails)}

for filter_name,filter in filters.items():
    filter.fit(train)
    for evaluator_name, evaluator in evaluators.items():
        print(f"{evaluator_name}, {filter_name}: {evaluator.evaluate(filter)}")




