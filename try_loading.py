from spam_classifier.dataset import load_email_from_enron, remove_duplicate_emails
fake_emails = load_email_from_enron("tests/test_data/emails.csv")
print(len(fake_emails))

print(len(remove_duplicate_emails(fake_emails)))
