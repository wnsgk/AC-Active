
import sys
import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler
from utils.utils import to_torch_dataloader
import heapq
import rdkit
from rdkit import Chem


class ActiveLearningDataset():
    def __init__(self, args):
        self.args = args
        
        self.smiles_index, self.index_smiles, self.smiles, self.fp, self.y, self.graph = self.load()

        self.idx_train, self.idx_screen = None, None
        self.x_train, self.y_train, self.smiles_train = None, None, None
        self.x_screen, self.y_screen, self.smiles_screen = None, None, None
        self.seed = args.seed
        self.RG = np.random.default_rng()

    def load(self):
        print('Loading Data!')
        if self.args.mode == "a" or self.args.mode == "e" :
            path = os.path.join("data", self.args.dataset, "screen")
        elif self.args.mode == "d":
            path = os.path.join("data_pcba", self.args.dataset, "screen")

        index_smiles = torch.load(os.path.join(path, 'index_smiles'))
        smiles_index = torch.load(os.path.join(path, 'smiles_index'))
        smiles = torch.load(os.path.join(path, 'smiles'))
        fp = torch.load(os.path.join(path, 'x'))
        y = torch.load(os.path.join(path, 'y'))

        if self.args.task == 'reg': 
            df = pd.read_csv(f'data/{self.args.dataset}/original/{self.args.dataset}_scores.csv')
            smiles_to_y = {
                Chem.MolToSmiles(Chem.MolFromSmiles(s)): -y
                for s, y in zip(df['smiles'], df['score'])
            }
            y = np.array([smiles_to_y[s] for s in smiles])

        if self.args.architecture == 'mlp':
            graph = None
        else:
            graph = torch.load(os.path.join(path, 'graphs2'))

        return smiles_index, index_smiles, smiles, fp, y, graph

    def construct_dataloader(self):
        if self.args.task == 'reg':
            train_loader_balanced = to_torch_dataloader(self.x_train, self.y_train, self.args.task, batch_size=self.args.infer_batch_size, shuffle=False, pin_memory=True)
        else:
            class_weights = [1 - sum(self.y_train == 0) / len(self.y_train), 1 - sum(self.y_train == 1) / len(self.y_train)]   # 0.02，0.98
            weights = [class_weights[i] for i in self.y_train]   # Get class weight to build a weighted random sampler to balance out this data
            sampler = WeightedRandomSampler(weights, num_samples=len(self.y_train), replacement=True)
            train_loader_balanced = to_torch_dataloader(self.x_train, self.y_train, self.args.task, batch_size=self.args.train_batch_size, sampler=sampler, shuffle=False, pin_memory=True)

        train_loader = to_torch_dataloader(self.x_train, self.y_train, self.args.task, batch_size=self.args.infer_batch_size, shuffle=False, pin_memory=True)
        screen_loader = to_torch_dataloader(self.x_screen, self.y_screen, self.args.task, batch_size=self.args.infer_batch_size, shuffle=False, pin_memory=True)

        return train_loader, train_loader_balanced, screen_loader
    

    def get_start_data(self):
        self.idx_train, self.idx_screen = self.get_start_idx()
        self.x_train, self.y_train, self.smiles_train = self.idx_to_data(self.idx_train)
        self.x_screen, self.y_screen, self.smiles_screen = self.idx_to_data(self.idx_screen)

    def add_data(self, smiles_pick):
        self.idx_train, self.idx_screen = self.add_idx(smiles_pick)
        self.x_train, self.y_train, self.smiles_train = self.idx_to_data(self.idx_train)
        self.x_screen, self.y_screen, self.smiles_screen = self.idx_to_data(self.idx_screen)
    def random(self, Y_mean: np.ndarray) -> np.ndarray:
        """Random acquistion score

        Parameters
        ----------
        Y_mean : np.ndarray
            an array of length equal to the number of random scores to generate.
            It is only used to determine the dimension of the output array, so the
            values contained in it are meaningless.

        Returns
        -------
        np.ndarray
            the random acquisition scores
        """
        return self.RG.random(len(Y_mean))

    def get_start_idx(self):
        if self.args.mode == "a":
            # get random active mol to start
            if self.args.task == 'reg':
                hit_idx = np.where(self.y > 9.5)[0]
            else:
                hit_idx = np.where(self.y == 1)[0]
            selected_hit_idx = hit_idx[np.random.choice(len(hit_idx), size=self.args.start_active_num, replace=False)]
            remained_other_idx = np.array([i for i in range(len(self.y)) if i not in selected_hit_idx])

            if self.args.ptal:
                U = self.random(np.empty(len(self.y)))
                heap = []
                remain_list = []
                for x, u in zip(remained_other_idx, U):
                    if len(heap) < self.args.start_num-self.args.start_active_num:
                        heapq.heappush(heap, (u, x))
                    else:
                        _, rejected_x = heapq.heappushpop(heap, (u, x))
                        remain_list.append(rejected_x)
                selected_other_idx = np.array([x for _, x in heap])
            else:
                selected_other_idx = np.random.choice(remained_other_idx, size=self.args.start_num-self.args.start_active_num)
            
            # rng = np.random.default_rng(seed=self.seed)
            # select_hit_idx = np.array([hit_idx[rng.integers(0, len(hit_idx))]])

            # # get the other random molecules
            # remaining_idxs = np.array([i for i in range(len(self.y)) if i not in select_hit_idx])
            # select_other_idx = rng.integers(0, len(remaining_idxs), self.args.start_num-self.args.start_active_num)

            idx_train = np.concatenate((selected_hit_idx, selected_other_idx))
            idx_train = np.random.permutation(idx_train)

        elif self.args.mode == "e":
            select_hit_and_other_idx = np.arange(0, self.args.start_num, 1)
            idx_train = select_hit_and_other_idx
            idx_train = np.random.permutation(idx_train)

        elif self.args.mode == "d":
            # get random active mol to start
            hit_idx = np.where(self.y == 1)[0]
            select_hit_idx = hit_idx[np.random.choice(len(hit_idx), size=self.args.start_active_num, replace=False)]

            # get other random inactive mol
            remain_inactive_idx = np.array([i for i in range(len(self.y)) if i not in hit_idx])
            select_inactive_idx = np.random.choice(remain_inactive_idx, size=self.args.start_num-self.args.start_active_num)

            idx_train = np.concatenate((select_hit_idx, select_inactive_idx))
            idx_train = np.random.permutation(idx_train)

        # idx left are screen_idx
        idx_screen = np.array([i for i in range(len(self.y)) if i not in idx_train])
        assert len(np.intersect1d(idx_screen, idx_train)) == 0, "Something went wrong selecting train/screen samples"

        return idx_train, idx_screen
    
    def add_idx(self, smiles_pick):
        pick_idx = np.array([self.smiles_index[smi] for smi in smiles_pick])

        idx_train = np.concatenate((self.idx_train, pick_idx))
        idx_screen = np.array([i for i in range(len(self.y)) if i not in idx_train])

        return idx_train, idx_screen
    
    def idx_to_data(self, idx):
        if type(idx) is int:
            idx = [idx]
        if self.args.architecture == 'mlp':
            return self.fp[idx], self.y[idx], self.smiles[idx]
        else:
            return [self.graph[i] for i in idx], self.y[idx], self.smiles[idx]
        

