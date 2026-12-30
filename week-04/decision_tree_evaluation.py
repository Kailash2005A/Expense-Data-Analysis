from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split,StratifiedKFold,cross_validate,cross_val_predict
from sklearn.tree import DecisionTreeClassifier,export_text
from sklearn.metrics import confusion_matrix,classification_report,accuracy_score,f1_score,precision_score,recall_score,mean_absolute_error,mean_squared_error,r2_score
OUT=Path(__file__).parent/"outputs"; OUT.mkdir(exist_ok=True); SEED=42
d=load_wine(); X,y=d.data,d.target
Xd,Xt,yd,yt=train_test_split(X,y,test_size=.25,random_state=SEED,stratify=y)
cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
depth_rows=[]
for depth in (1,3,5):
 s=cross_validate(DecisionTreeClassifier(max_depth=depth,random_state=SEED),Xd,yd,cv=cv,scoring="f1_macro",return_train_score=True)
 depth_rows.append({"max_depth":depth,"train_macro_f1_mean":float(s["train_score"].mean()),"development_macro_f1_mean":float(s["test_score"].mean()),"development_macro_f1_std":float(s["test_score"].std()),"gap":float(s["train_score"].mean()-s["test_score"].mean())})
pd.DataFrame(depth_rows).to_csv(OUT/"depth_comparison.csv",index=False)
rows=[]
for depth in (1,2,3,4,5,None):
 for leaf in (1,2,4):
  s=cross_validate(DecisionTreeClassifier(max_depth=depth,min_samples_leaf=leaf,random_state=SEED),Xd,yd,cv=cv,scoring="f1_macro",return_train_score=True)
  rows.append({"max_depth":"unrestricted" if depth is None else depth,"min_samples_leaf":leaf,"train_macro_f1_mean":float(s["train_score"].mean()),"development_macro_f1_mean":float(s["test_score"].mean()),"development_macro_f1_std":float(s["test_score"].std()),"gap":float(s["train_score"].mean()-s["test_score"].mean())})
grid=pd.DataFrame(rows).sort_values(["development_macro_f1_mean","development_macro_f1_std"],ascending=[False,True]); grid.to_csv(OUT/"candidate_grid_results.csv",index=False)
best=grid.iloc[0]; depth=None if best.max_depth=="unrestricted" else int(best.max_depth); leaf=int(best.min_samples_leaf)
model=DecisionTreeClassifier(max_depth=depth,min_samples_leaf=leaf,random_state=SEED).fit(Xd,yd)
pred=model.predict(Xt); cm=confusion_matrix(yt,pred); report=classification_report(yt,pred,target_names=d.target_names,output_dict=True)
pd.DataFrame(cm,index=d.target_names,columns=d.target_names).to_csv(OUT/"confusion_matrix.csv")
pd.DataFrame(report).T.to_csv(OUT/"per_class_scores.csv")
pd.DataFrame({"actual_class":[d.target_names[i] for i in yt],"predicted_class":[d.target_names[i] for i in pred],"correct":yt==pred}).to_csv(OUT/"heldout_predictions.csv",index=False)
(OUT/"selected_tree.txt").write_text(export_text(model,feature_names=list(d.feature_names)))
oof=cross_val_predict(DecisionTreeClassifier(max_depth=1,random_state=SEED),Xd,yd,cv=cv); err=np.flatnonzero(yd!=oof); i=int(err[0])
actual=np.array([3.,5.,2.,7.]); estimate=np.array([2.5,5.5,2.,6.])
tp=int(((yt==0)&(pred==0)).sum()); fp=int(((yt!=0)&(pred==0)).sum()); fn=int(((yt==0)&(pred!=0)).sum())
p=tp/(tp+fp) if tp+fp else 0.; r=tp/(tp+fn) if tp+fn else 0.
summary={"dataset":"scikit-learn load_wine","split":{"strategy":"stratified 75/25","seed":SEED,"development_rows":len(yd),"test_rows":len(yt)},"depth_comparison":depth_rows,"selected":{"max_depth":depth,"min_samples_leaf":leaf},"test":{"accuracy":float(accuracy_score(yt,pred)),"macro_f1":float(f1_score(yt,pred,average="macro")),"confusion_matrix":cm.tolist(),"matrix_total":int(cm.sum())},"manual_class_0":{"precision":p,"recall":r,"sklearn_precision":float(precision_score(yt,pred,labels=[0],average="macro",zero_division=0)),"sklearn_recall":float(recall_score(yt,pred,labels=[0],average="macro",zero_division=0))},"depth1_development_oof_error":{"actual":str(d.target_names[int(yd[i])]),"predicted":str(d.target_names[int(oof[i])]),"row":i},"regression":{"actual":actual.tolist(),"predicted":estimate.tolist(),"mae":float(mean_absolute_error(actual,estimate)),"mse":float(mean_squared_error(actual,estimate)),"rmse":float(np.sqrt(mean_squared_error(actual,estimate))),"r2":float(r2_score(actual,estimate))},"test_policy":"Held-out test data is used once after tuning on development folds; it is not a tuning dataset."}
assert pred.shape==(len(yt),) and set(pred).issubset(set(y)) and cm.sum()==len(yt) and len(model.predict(Xt[:1]))==1
try: model.predict(np.empty((0,X.shape[1])))
except ValueError: empty="ValueError as expected"
else: raise AssertionError("empty batch accepted")
assert abs(p-summary["manual_class_0"]["sklearn_precision"])<1e-12 and abs(r-summary["manual_class_0"]["sklearn_recall"])<1e-12 and abs(summary["regression"]["mae"]-.5)<1e-12
summary["checks"]={"prediction_shape":list(pred.shape),"valid_classes":True,"confusion_total_matches_test":True,"single_row_prediction":True,"empty_batch":empty,"manual_precision_recall_match":True,"numeric_mae_expected_0_5":True}
(OUT/"run_summary.json").write_text(json.dumps(summary,indent=2))
print("Selected tree",depth,leaf,"test accuracy",summary["test"]["accuracy"],"macro-F1",summary["test"]["macro_f1"])
print(pd.DataFrame(cm,index=d.target_names,columns=d.target_names))
print("Depth-1 development CV error:",summary["depth1_development_oof_error"])
