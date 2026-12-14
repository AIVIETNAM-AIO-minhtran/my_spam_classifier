from spam_classifier.dataset import Email
class AlwaysNotSpamFilter:
    def __init__(self):
        pass
    def fit(self):
        pass
    def predict(self, email: Email):
        return (False,0.0)
    