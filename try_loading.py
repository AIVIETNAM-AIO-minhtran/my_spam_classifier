from spam_classifier.dataset import load_email_from_enron, remove_duplicate_emails, split_emails
fake_emails = load_email_from_enron("tests/test_data/emails.csv")
print(len(fake_emails))

print(len(remove_duplicate_emails(fake_emails)))
print(split_emails(fake_emails, seed = 42))
print("------")
print(split_emails(fake_emails, seed = 2))