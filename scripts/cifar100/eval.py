import numpy as np
import pandas as pd 
import torch 
import os

from regularization_and_sc.cifar.utils import get_network, get_train_val_dataloader, get_test_dataloader
from regularization_and_sc.utils import metrics, measures
from regularization_and_sc.eval import evaluate_on_dataloader_dict, test

from omegaconf import OmegaConf, DictConfig
import hydra
from hydra.utils import instantiate

CONFIG_PATH = "/home/pedro-pordeus/regularization_and_sc/conf/cifar"
@hydra.main(version_base="1.3", config_path=CONFIG_PATH, config_name="config")
def main(cfg:DictConfig) -> None:
    metrics_df = pd.DataFrame()
    _, valloader, *eval_trainloader = get_train_val_dataloader(
                        num_workers=2,
                        val_prop=cfg.eval.valid_prop,
                        random_seed=(cfg.fold+1)*cfg.eval.data_seed,
                        val_batchsize=2048,
                        eval_trainloader=cfg.eval.metrics.get('train') is not None
                    )

    testloader = get_test_dataloader(batch_size=2048, num_workers=2)
    
    model = instantiate(cfg.model)
    """set_model = cfg.eval.get('set_model')
    if set_model is not None:
        steps = set_model if OmegaConf.is_list(set_model) else [set_model]
        for step in steps:
            instantiate(step, model)"""
    model.load_state_dict(torch.load(f"{cfg.eval.model.path}/weights/{cfg.eval.model.weights_name}.pt"))
    
    model.to('cuda' if torch.cuda.is_available() else 'cpu')

    eval_loaders = {'val':valloader, 'test':testloader, 'train':eval_trainloader[0]} if len(eval_trainloader) else {'val':valloader, 'test':testloader}

    metrics_dict = instantiate(cfg.eval.metrics)

    os.makedirs(f"{cfg.eval.model.path}/labels", exist_ok=True)
    log = {}
    for split in eval_loaders.keys():
        log_dicts, logits, labels = test(model=model, dataloader=eval_loaders[split], 
                                        metrics_dict=metrics_dict[split], split_name=split, 
                                        return_logits=True, return_labels=True)
        os.makedirs(f"{cfg.eval.model.path}/logits/{split}", exist_ok=True)
        torch.save(logits, f"{cfg.eval.model.path}/logits/{split}/{cfg.eval.model.weights_name}.pt")
        torch.save(labels, f"{cfg.eval.model.path}/labels/{split}_labels_fold_{cfg.fold}.pt")
        log.update(log_dicts)
    
    path = f"{cfg.eval.model.path}/eval_dfs/{cfg.eval.metrics_df_name}.pkl"
    new_row = pd.DataFrame([log], index=[cfg.fold])
    if os.path.exists(path):
        old = pd.read_pickle(path)
        metrics_df = pd.concat([old.drop(index=cfg.fold, errors="ignore"), new_row])
    else:
        metrics_df = new_row
    if not os.path.exists(f"{cfg.eval.model.path}/eval_dfs"):
        os.makedirs(f"{cfg.eval.model.path}/eval_dfs")
    metrics_df.to_pickle(f"{cfg.eval.model.path}/eval_dfs/{cfg.eval.metrics_df_name}.pkl")

if __name__ == "__main__":
    main()