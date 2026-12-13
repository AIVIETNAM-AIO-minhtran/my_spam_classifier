from spam_classifier.dataset import load_email_from_enron, remove_duplicate_emails, split_emails
from spam_classifier.preprocessing import Preprocessor
from spam_classifier.filters import AlwaysNotSpam,WordScoreFilter,NaiveBayesFilter
from spam_classifier.evaluation import Evaluator

#Load, clean, split emails
emails = load_email_from_enron("data/raw/enron_spam_data.csv")
cleaned_emails = remove_duplicate_emails(emails)
train,test = split_emails(cleaned_emails)
# print(f"""Number of emails before remove: {len(emails)}
#           Number of emails after remove {len(cleaned_emails)}
#           Number of train emails: {len(train)}
#           Number of test emails: {len(test)}""")

#Tokenize, remove stop words for email
keep_all = Preprocessor([])
# tokenized_training_emails = keep_all.tokenize_emails(train)

#Put processed emails in filter
f1 = AlwaysNotSpam()
f2 = WordScoreFilter(keep_all, min_count=2)
f3 = NaiveBayesFilter(keep_all, min_count = 2)
f1.fit()
f2.fit(train)
f3.fit(train)
filters = {"AlwaysNotSpam":f1,
               "WordScoreFilter":f2,
               "NaiveBayesFilter":f3
}
print('Done fitting')

#Evaluate email outputs
evaluator = Evaluator(test)
for filter_name,filter in filters.items():
    print(f"{filter_name}: {evaluator.evaluate(filter)}")


