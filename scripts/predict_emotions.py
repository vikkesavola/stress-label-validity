from transformers import pipeline
import pandas as pd




def load_excel(filepath): 
  data = pd.read_excel(filepath)
  return data

def load_csv(filepath):
  data = pd.read_csv(filepath)
  return data


def rc_predict(df, classifier):
  x = classifier(df['Body_Title'].tolist())
  pred = pd.DataFrame(x)
  pred = pred.rename(columns={'label' : 'emotion', 'score' : 'emotion_confidence'})
  return df.join(pred)

def dr_predict(df, classifier):
  x = classifier(df['text'].tolist())
  pred = pd.DataFrame(x)
  pred = pred.rename(columns={'label' : 'emotion', 'score' : 'emotion_confidence'})
  return df.join(pred)

def tokenize(classifier):
   x = classifier.tokenizer(text=["I love using transformers. The best part is wide range of support and its easy to use", "I love using transformers. The best part is wide range of support and its easy to use"])



def main():

  classifier = pipeline("text-classification",model='bhadresh-savani/roberta-base-emotion', truncation=True, batch_size=8)

#  rc = load_data("../data/raw/reddit_combi.xlsx")
#  rc_results = rc_predict(rc, classifier)
#  rc_results.to_csv("../data/processed/rc_predictions.csv", index=False)

  dr = load_csv("../data/processed/dreaddit_combined.csv")
  dr_results = dr_predict(dr, classifier)
  dr_results.to_csv("../data/processed/dr_predictions.csv", index=False)

if __name__ == "__main__":
    main()