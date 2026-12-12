from spam_classifier.dataset import Email
class Evaluator:
    def __init__(self,test_emails:list[Email]):
        self.test_emails = test_emails
    def evaluate(self, spam_filter) -> dict:
        tp=0
        tn=0
        fp=0
        fn=0
        for email in self.test_emails:
            prediction, confidence_score = spam_filter.predict(email)
            label = email.is_spam
            if label == True:
                if prediction==label:
                    tp+=1
                else:
                    fp+=1
            else:
                if prediction==label:
                    tn +=1
                else:
                    fn+=1
        accuracy = (tp+tn)/(tp+tn+fp+fn) 
        recall = tp/(tp+fn) if tp+fn>0 else 0.0
        precision = tp/(tp+fp) if tp+fp>0 else 0.0
        f1 = (2*recall*precision)/(recall+precision) if recall+precision>0 else 0.0
        fpr = fp/(tn+fp) if tn+tp >0 else 0.0
        return {"accuracy":accuracy, "recall": recall,"precision": precision,"f1":f1,"fpr":fpr}



