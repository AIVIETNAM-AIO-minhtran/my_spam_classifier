from spam_classifier.dataset.email_message import Email
e = Email (subject = 'weekly report', message= 'this is the report for this week', is_spam = False)
print(e.get_text())
