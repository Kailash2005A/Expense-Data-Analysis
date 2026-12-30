from pathlib import Path
import json
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
OUT=Path(__file__).parent/"outputs"; OUT.mkdir(exist_ok=True)
d=load_iris()
Xtr,Xte,ytr,yte=train_test_split(d.data,d.target,test_size=.25,random_state=42,stratify=d.target)
model=DecisionTreeClassifier(max_depth=3,random_state=42).fit(Xtr,ytr)
pred=model.predict(Xte); cm=confusion_matrix(yte,pred)
result={"dataset":"scikit-learn load_iris","train_rows":len(ytr),"test_rows":len(yte),"accuracy":float(accuracy_score(yte,pred)),"macro_f1":float(f1_score(yte,pred,average="macro")),"confusion_matrix":cm.tolist(),"classification_report":classification_report(yte,pred,target_names=d.target_names,output_dict=True)}
(OUT/"walkthrough_output.json").write_text(json.dumps(result,indent=2))
pd.DataFrame(cm,index=d.target_names,columns=d.target_names).to_csv(OUT/"walkthrough_confusion_matrix.csv")
print("Iris walkthrough accuracy:",result["accuracy"],"macro-F1:",result["macro_f1"])
print(pd.DataFrame(cm,index=d.target_names,columns=d.target_names))
