"""Training script with MLflow experiment tracking.
Usage: python -m src.model.train --data_dir data/raw --arch mobilenet --epochs 5
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import mlflow, mlflow.pytorch

from src.data.dataset import RoadDamageDataset, split_dataset, IDX_TO_CLASS
from src.data.preprocess import get_train_transform, get_eval_transform
from src.model.architecture import build_model, count_params


def set_seed(s):
    import random; random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

def evaluate(model, loader, device, criterion):
    model.eval(); loss_s=correct=total=0; preds=[]; labels=[]
    with torch.no_grad():
        for x,y in loader:
            x,y=x.to(device),y.to(device); out=model(x)
            loss_s+=criterion(out,y).item()*x.size(0)
            p=out.argmax(1); correct+=(p==y).sum().item(); total+=x.size(0)
            preds+=p.cpu().tolist(); labels+=y.cpu().tolist()
    return loss_s/total, correct/total, preds, labels

def train_epoch(model, loader, device, criterion, optimizer):
    model.train(); loss_s=correct=total=0
    for x,y in loader:
        x,y=x.to(device),y.to(device); optimizer.zero_grad()
        out=model(x); loss=criterion(out,y); loss.backward(); optimizer.step()
        loss_s+=loss.item()*x.size(0); correct+=(out.argmax(1)==y).sum().item(); total+=x.size(0)
    return loss_s/total, correct/total

def main(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    full_tr = RoadDamageDataset(args.data_dir, transform=get_train_transform())
    full_ev = RoadDamageDataset(args.data_dir, transform=get_eval_transform())
    train_ds,_,_ = split_dataset(full_tr, seed=args.seed)
    _,val_ds,test_ds = split_dataset(full_ev, seed=args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, num_workers=args.workers)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size, num_workers=args.workers)

    model = build_model(args.arch).to(device)
    params = count_params(model)
    print(f"[model] {args.arch} params={params}")
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    mlflow.set_tracking_uri(args.mlflow_uri)
    mlflow.set_experiment(args.experiment_name)

    with mlflow.start_run(run_name=args.run_name):
        mlflow.log_params({"arch":args.arch,"epochs":args.epochs,"lr":args.lr,
                           "batch_size":args.batch_size,"seed":args.seed,**params})
        history={"train_loss":[],"val_loss":[],"train_acc":[],"val_acc":[]}
        best_val_acc=0; Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        best_path = Path(args.output_dir)/"model.pt"
        t0 = time.time()

        for epoch in range(1, args.epochs+1):
            tl,ta = train_epoch(model, train_loader, device, criterion, optimizer)
            vl,va,_,_ = evaluate(model, val_loader, device, criterion)
            history["train_loss"].append(tl); history["val_loss"].append(vl)
            history["train_acc"].append(ta);  history["val_acc"].append(va)
            print(f"[{epoch:2d}] train_loss={tl:.4f} acc={ta:.4f}  val_loss={vl:.4f} acc={va:.4f}")
            mlflow.log_metrics({"train_loss":tl,"val_loss":vl,"train_acc":ta,"val_acc":va}, step=epoch)
            if va > best_val_acc:
                best_val_acc=va; torch.save({"state_dict":model.state_dict(),"arch":args.arch}, best_path)

        test_loss,test_acc,preds,labels = evaluate(model, test_loader, device, criterion)
        print(f"[test] loss={test_loss:.4f} acc={test_acc:.4f}")
        mlflow.log_metrics({"test_acc":test_acc,"test_loss":test_loss,"train_seconds":round(time.time()-t0,1)})

        # Plots
        fig,ax=plt.subplots(1,2,figsize=(11,4))
        ep=range(1,args.epochs+1)
        ax[0].plot(ep,history["train_loss"],label="train"); ax[0].plot(ep,history["val_loss"],label="val")
        ax[0].set_title("Loss"); ax[0].legend(); ax[0].grid(alpha=0.3)
        ax[1].plot(ep,history["train_acc"],label="train"); ax[1].plot(ep,history["val_acc"],label="val")
        ax[1].set_title("Accuracy"); ax[1].legend(); ax[1].grid(alpha=0.3)
        plt.tight_layout(); curves=Path(args.output_dir)/"loss_curves.png"
        plt.savefig(curves,dpi=120); plt.close()

        cm=confusion_matrix(labels,preds)
        fig,ax=plt.subplots(figsize=(4,4))
        ax.imshow(cm,cmap="Blues")
        for i in range(2):
            for j in range(2): ax.text(j,i,str(cm[i,j]),ha="center",va="center")
        ax.set_xticks([0,1]); ax.set_yticks([0,1])
        ax.set_xticklabels(["crack","pothole"]); ax.set_yticklabels(["crack","pothole"])
        ax.set_title("Confusion matrix"); plt.tight_layout()
        cm_path=Path(args.output_dir)/"confusion_matrix.png"
        plt.savefig(cm_path,dpi=120); plt.close()

        report=classification_report(labels,preds,target_names=["crack","pothole"],output_dict=True)
        rp=Path(args.output_dir)/"classification_report.json"
        rp.write_text(json.dumps(report,indent=2))

        for f in [curves, cm_path, rp, best_path]: mlflow.log_artifact(str(f))
        mlflow.pytorch.log_model(model,"model")
        manifest={"arch":args.arch,"test_acc":round(test_acc,4),"model_path":str(best_path.resolve())}
        (Path(args.output_dir)/"manifest.json").write_text(json.dumps(manifest,indent=2))
        print(f"[done] model → {best_path}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/raw")
    ap.add_argument("--arch", choices=["baseline","mobilenet"], default="mobilenet")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output_dir", default="artifacts")
    ap.add_argument("--experiment_name", default="road_damage_mlops")
    ap.add_argument("--run_name", default=None)
    ap.add_argument("--mlflow_uri", default="file:./mlruns")
    main(ap.parse_args())
