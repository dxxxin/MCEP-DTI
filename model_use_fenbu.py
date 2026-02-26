import pickle
import numpy as np
import torch
from sklearn.model_selection import KFold
from models.attention_mlp import AttentionFusionClassifier
from utils.utils import get_data,evaluate_model,MultiFeatureDataset,create_data_loader
import pickle
import torch
import numpy as np
from sklearn.metrics import roc_curve, precision_recall_curve, precision_score, recall_score,\
      f1_score, matthews_corrcoef,roc_auc_score, average_precision_score, accuracy_score
import pandas as pd

def evaluate_model(model,val_loader,device):
    model.eval()
    all_probs = []
    all_labels = []
    with torch.no_grad():
        for inputs_batch, labels_batch in val_loader:
            inputs_batch = [x.to(device) for x in inputs_batch]
            labels_batch = labels_batch.cpu().numpy()
            logits, _ = model(inputs_batch)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels_batch)
    return all_probs

def load_data(file):
    with open(file, 'rb') as f:
        data = pickle.load(f)
    return data
def get_data(files_name): #D:\DTI-Multimodal\result\

    f1 = f"D:/DTI-Multimodal/data/新建文件夹/{files_name}/{files_name}_drug_mol2vec_list.pkl"
    #f1 = f"D:/DTI-Multimodal/data/{files_name}/{files_name}_model_300dim.pkl"
    f2 = f"D:/DTI-Multimodal/data/新建文件夹/{files_name}/{files_name}_DeepChemChemBERTa-77M-MLM_list.pkl"
    f3 = f"D:/DTI-Multimodal/data/新建文件夹/{files_name}/{files_name}_esm2_t33_650M_UR50D_list.pkl"
    f4 = f"D:/DTI-Multimodal/data/新建文件夹/{files_name}/{files_name}_prot_t5_protein_prot_T5_list.pkl"
    f5 = f"D:/DTI-Multimodal/data/新建文件夹/{files_name}/{files_name}_drug_protein_label_list.pkl"

    drug_MODEL_300_dim_list  = load_data(f1)
    drug_chemberta_list      = load_data(f2)
    protein_esm_list         = load_data(f3)
    protein_prot_bert_list   = load_data(f4)
    drug_protein_label_list  = load_data(f5)
    labels_tensor = torch.tensor(drug_protein_label_list, dtype=torch.float32)

    drug_MODEL_300_dim  = torch.stack(drug_MODEL_300_dim_list).float()
    drug_chemberta     = torch.stack(drug_chemberta_list).float()
    protein_esm        = torch.stack(protein_esm_list).float()
    protein_prot_bert  = torch.stack(protein_prot_bert_list).float()
    #drug_maccs         = torch.stack(drug_maccs_list).float()
    return drug_MODEL_300_dim ,drug_chemberta ,protein_esm ,protein_prot_bert ,labels_tensor
#D:\DTI-Multimodal\result\
model_type = "MCEP_FULL_FOLD_3.joblib"
model_save_file = "D:/DTI-Multimodal/result/MCEP_FULL_FOLD_3.joblib" #MCEP_FULL_FOLD_4.joblib
files_name = "drug5"#drug_protein_filtered_human yanzheng
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
M ,C  ,E ,P,labels_tensor =get_data(files_name)
print(M.shape)
print(C.shape)
print(E.shape)
print(P.shape)
feature_tensors = [M ,C ,E,P]

test_dataset = MultiFeatureDataset(feature_tensors,labels_tensor)
test_loader = create_data_loader(test_dataset, batch_size=8192, shuffle=False)

input_dims = [tensor.shape[1] for tensor in feature_tensors]
model = AttentionFusionClassifier(input_dims=input_dims,projection_dim=512,mlp_dim=320,num_heads=8).to(device)
model.load_state_dict(torch.load(model_save_file))
all_probs = evaluate_model(model, test_loader, device)
df = pd.DataFrame(all_probs, columns=['probability'])
print(df)
df.to_csv(f'D:/DTI-Multimodal/data/新建文件夹/{files_name}_{model_type}.csv', index=False)

